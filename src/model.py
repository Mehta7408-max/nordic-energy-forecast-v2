"""
model.py — GNN + Transformer Hybrid Model for Nordic Energy Price Forecasting.

Architecture:
    ┌─────────────────────────────────────────┐
    │  Input: Sequence of graph snapshots      │
    │  (seq_len × num_zones × features)        │
    └──────────────┬──────────────────────────┘
                   ▼
    ┌─────────────────────────────────────────┐
    │  Graph Neural Network (GATv2Conv)        │
    │  "Let each zone learn from neighbors"    │
    │  Applied independently to each timestep  │
    │  Output: spatially-aware node embeddings │
    └──────────────┬──────────────────────────┘
                   ▼
    ┌─────────────────────────────────────────┐
    │  Transformer Encoder                     │
    │  "Learn temporal patterns across time"   │
    │  Self-attention over the sequence         │
    │  Output: temporal-spatial embeddings      │
    └──────────────┬──────────────────────────┘
                   ▼
    ┌─────────────────────────────────────────┐
    │  Forecast Head (MLP)                     │
    │  "Predict next hour price per zone"      │
    │  Output: (num_zones,) predicted prices   │
    └─────────────────────────────────────────┘

Uses:
- GATv2Conv (Graph Attention Network v2) for spatial message passing
- Standard Transformer encoder for temporal dependencies
- Simple MLP forecast head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATv2Conv
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    print("⚠️  torch_geometric not installed. Using fallback GNN.")

from configs.settings import GNN_CONFIG, TEMPORAL_CONFIG


# ── Fallback GNN layer (if PyG not installed) ─────────────────────

class SimpleGraphConv(nn.Module):
    """
    Simple graph convolution without PyTorch Geometric.
    Implements: h_i' = W1 * h_i + W2 * mean(h_j for j in neighbors(i))
    """
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.neigh_lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (num_nodes, in_dim)
            edge_index: (2, num_edges) — source→target
        """
        num_nodes = x.size(0)
        src, dst = edge_index[0], edge_index[1]

        # Aggregate neighbor features (mean)
        neigh_sum = torch.zeros(num_nodes, x.size(1), device=x.device)
        neigh_count = torch.zeros(num_nodes, 1, device=x.device)
        neigh_sum.index_add_(0, dst, x[src])
        neigh_count.index_add_(0, dst, torch.ones(len(src), 1, device=x.device))
        neigh_count = neigh_count.clamp(min=1)
        neigh_mean = neigh_sum / neigh_count

        return F.relu(self.self_lin(x) + self.neigh_lin(neigh_mean))


# ── GNN Module (Spatial Learning) ─────────────────────────────────

class SpatialGNN(nn.Module):
    """
    Graph Neural Network for spatial learning across zones.

    Processes one graph snapshot at a time.
    Each zone (node) exchanges information with connected zones.

    After this module, DK1's representation contains information
    about NO2, SE3, DK2 etc. — the cross-border effects.
    """

    def __init__(
        self,
        node_input_dim: int,
        static_dim: int = 7,
        hidden_dim: int = GNN_CONFIG["gnn_hidden_dim"],
        output_dim: int = GNN_CONFIG["gnn_output_dim"],
        num_layers: int = GNN_CONFIG["gnn_layers"],
        dropout: float = GNN_CONFIG["dropout"],
    ):
        super().__init__()

        # Project input features + static features to hidden dim
        self.input_proj = nn.Linear(node_input_dim + static_dim, hidden_dim)

        # GNN layers
        self.gnn_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()

        for i in range(num_layers):
            in_dim = hidden_dim
            out_dim = hidden_dim if i < num_layers - 1 else output_dim

            if HAS_PYG:
                self.gnn_layers.append(GATv2Conv(in_dim, out_dim, heads=1, concat=False))
            else:
                self.gnn_layers.append(SimpleGraphConv(in_dim, out_dim))

            self.layer_norms.append(nn.LayerNorm(out_dim))

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        static_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Process one graph snapshot.

        Args:
            node_features:  (num_zones, node_feature_dim)
            edge_index:     (2, num_edges)
            static_features: (num_zones, static_dim)

        Returns:
            (num_zones, gnn_output_dim) — spatially-aware zone embeddings
        """
        # Concatenate dynamic + static features
        x = torch.cat([node_features, static_features], dim=-1)
        x = F.relu(self.input_proj(x))

        # Apply GNN layers with residual connections
        for i, (gnn, norm) in enumerate(zip(self.gnn_layers, self.layer_norms)):
            residual = x
            x = gnn(x, edge_index)
            x = norm(x)
            if x.shape == residual.shape:
                x = x + residual  # residual connection
            x = F.relu(x)
            x = self.dropout(x)

        return x


# ── Temporal Module (Transformer) ─────────────────────────────────

class TemporalTransformer(nn.Module):
    """
    Transformer encoder for temporal pattern learning.

    Takes a sequence of spatially-aware embeddings (from GNN)
    and learns patterns across time (daily cycles, weekly patterns,
    lagged effects like "hydro drop → price rise 12h later").

    Input:  (batch, seq_len, num_zones * gnn_output_dim)
    Output: (batch, num_zones * gnn_output_dim)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = TEMPORAL_CONFIG["hidden_dim"],
        num_heads: int = TEMPORAL_CONFIG["num_heads"],
        num_layers: int = TEMPORAL_CONFIG["num_layers"],
        dropout: float = TEMPORAL_CONFIG["dropout"],
        max_seq_len: int = TEMPORAL_CONFIG["seq_length"],
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Learnable positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.01)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_proj = nn.Linear(hidden_dim, input_dim)
        self.layer_norm = nn.LayerNorm(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim) — sequence of GNN outputs

        Returns:
            (batch, input_dim) — temporal summary for the last timestep
        """
        seq_len = x.size(1)

        # Project to transformer dimension
        x = self.input_proj(x)

        # Add positional encoding
        x = x + self.pos_encoding[:, :seq_len, :]

        # Create causal mask (each timestep can only attend to past)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device) * float("-inf"),
            diagonal=1,
        )

        # Apply transformer
        x = self.transformer(x, mask=causal_mask)

        # Take the last timestep's output
        x = x[:, -1, :]  # (batch, hidden_dim)

        # Project back
        x = self.output_proj(x)
        x = self.layer_norm(x)

        return x


# ── Forecast Head ─────────────────────────────────────────────────

class ForecastHead(nn.Module):
    """
    Simple MLP that takes temporal-spatial embeddings
    and predicts the next hour's price for each zone.
    """

    def __init__(self, input_dim: int, num_zones: int, hidden_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_zones),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_dim) — temporal-spatial embedding

        Returns:
            (batch, num_zones) — predicted price per zone
        """
        return self.mlp(x)


# ── Full Model ────────────────────────────────────────────────────

class NordicPriceForecastModel(nn.Module):
    """
    Complete GNN + Transformer model for Nordic energy price forecasting.

    Pipeline:
    1. For each timestep in the sequence:
       - Apply GNN to get spatially-aware zone embeddings
    2. Stack all timestep embeddings into a sequence
    3. Apply Transformer to learn temporal patterns
    4. Apply forecast head to predict next hour's prices
    """

    def __init__(
        self,
        node_feature_dim: int,
        static_feature_dim: int = 7,
        num_zones: int = 13,
        gnn_hidden: int = GNN_CONFIG["gnn_hidden_dim"],
        gnn_output: int = GNN_CONFIG["gnn_output_dim"],
        gnn_layers: int = GNN_CONFIG["gnn_layers"],
        temporal_hidden: int = TEMPORAL_CONFIG["hidden_dim"],
        temporal_heads: int = TEMPORAL_CONFIG["num_heads"],
        temporal_layers: int = TEMPORAL_CONFIG["num_layers"],
        dropout: float = 0.1,
        seq_length: int = TEMPORAL_CONFIG["seq_length"],
    ):
        super().__init__()

        self.num_zones = num_zones
        self.gnn_output = gnn_output

        # Spatial module
        self.spatial_gnn = SpatialGNN(
            node_input_dim=node_feature_dim,
            static_dim=static_feature_dim,
            hidden_dim=gnn_hidden,
            output_dim=gnn_output,
            num_layers=gnn_layers,
            dropout=dropout,
        )

        # Temporal module
        # Input dim = num_zones * gnn_output_dim (flattened graph)
        temporal_input_dim = num_zones * gnn_output
        self.temporal_transformer = TemporalTransformer(
            input_dim=temporal_input_dim,
            hidden_dim=temporal_hidden,
            num_heads=temporal_heads,
            num_layers=temporal_layers,
            dropout=dropout,
            max_seq_len=seq_length,
        )

        # Forecast head
        self.forecast_head = ForecastHead(
            input_dim=temporal_input_dim,
            num_zones=num_zones,
            hidden_dim=gnn_hidden,
        )

        # Parameter count
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  🧠 Model parameters: {trainable_params:,} trainable / {total_params:,} total")

    def forward(
        self,
        node_features_seq: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features_seq: torch.Tensor,
        static_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Full forward pass.

        Args:
            node_features_seq:  (batch, seq_len, num_zones, node_features)
            edge_index:         (2, num_edges)
            edge_features_seq:  (batch, seq_len, num_edges, edge_dim)
            static_features:    (num_zones, static_dim)

        Returns:
            (batch, num_zones) — predicted prices
        """
        batch_size, seq_len = node_features_seq.shape[:2]

        # Process each timestep through GNN
        gnn_outputs = []
        for t in range(seq_len):
            # Get features for this timestep across all batches
            timestep_outputs = []
            for b in range(batch_size):
                node_feat = node_features_seq[b, t]  # (num_zones, features)
                gnn_out = self.spatial_gnn(node_feat, edge_index, static_features)
                timestep_outputs.append(gnn_out.flatten())  # (num_zones * gnn_output)

            gnn_outputs.append(torch.stack(timestep_outputs))  # (batch, num_zones * gnn_output)

        # Stack into sequence: (batch, seq_len, num_zones * gnn_output)
        gnn_sequence = torch.stack(gnn_outputs, dim=1)

        # Apply temporal transformer
        temporal_out = self.temporal_transformer(gnn_sequence)  # (batch, num_zones * gnn_output)

        # Predict prices
        predictions = self.forecast_head(temporal_out)  # (batch, num_zones)

        return predictions


class NordicLSTMModel(nn.Module):
    """
    LSTM-based alternative model for comparison.
    Same input/output interface as the GNN+Transformer model.
    """

    def __init__(
        self,
        node_feature_dim: int,
        static_feature_dim: int = 7,
        num_zones: int = 13,
        gnn_hidden: int = GNN_CONFIG["gnn_hidden_dim"],
        gnn_output: int = GNN_CONFIG["gnn_output_dim"],
        gnn_layers: int = GNN_CONFIG["gnn_layers"],
        hidden_dim: int = TEMPORAL_CONFIG["hidden_dim"],
        num_lstm_layers: int = 2,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.num_zones = num_zones

        # Same GNN for spatial
        self.spatial_gnn = SpatialGNN(
            node_input_dim=node_feature_dim,
            static_dim=static_feature_dim,
            hidden_dim=gnn_hidden,
            output_dim=gnn_output,
            num_layers=gnn_layers,
            dropout=dropout,
        )

        input_dim = num_zones * gnn_output
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0,
        )

        self.forecast_head = ForecastHead(
            input_dim=hidden_dim,
            num_zones=num_zones,
            hidden_dim=gnn_hidden,
        )

        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  🧠 LSTM Model parameters: {total_params:,} trainable")

    def forward(self, node_features_seq, edge_index, edge_features_seq, static_features):
        batch_size, seq_len = node_features_seq.shape[:2]

        gnn_outputs = []
        for t in range(seq_len):
            timestep_outputs = []
            for b in range(batch_size):
                node_feat = node_features_seq[b, t]
                gnn_out = self.spatial_gnn(node_feat, edge_index, static_features)
                timestep_outputs.append(gnn_out.flatten())
            gnn_outputs.append(torch.stack(timestep_outputs))

        gnn_sequence = torch.stack(gnn_outputs, dim=1)
        lstm_out, _ = self.lstm(gnn_sequence)
        last_hidden = lstm_out[:, -1, :]
        predictions = self.forecast_head(last_hidden)
        return predictions


if __name__ == "__main__":
    # Quick test
    print("Testing model instantiation...")
    num_zones = 13
    node_feat_dim = 22
    seq_len = 24  # short sequence for test

    model = NordicPriceForecastModel(
        node_feature_dim=node_feat_dim,
        num_zones=num_zones,
        seq_length=seq_len,
    )

    # Dummy data
    batch = 2
    x = torch.randn(batch, seq_len, num_zones, node_feat_dim)
    ei = torch.randint(0, num_zones, (2, 40))
    ef = torch.randn(batch, seq_len, 40, 1)
    sf = torch.randn(num_zones, 7)

    out = model(x, ei, ef, sf)
    print(f"Output shape: {out.shape}")  # Should be (batch, num_zones)
    print("✅ Model test passed!")
