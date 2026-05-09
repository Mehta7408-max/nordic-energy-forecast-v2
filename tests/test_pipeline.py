"""
test_pipeline.py — Tests for the Nordic Energy Forecast V2 pipeline.

Run: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestSettings:
    def test_zones_count(self):
        from configs.settings import ZONES, ZONE_LIST
        assert len(ZONES) == 12
        assert len(ZONE_LIST) == 12

    def test_all_zones_have_metadata(self):
        from configs.settings import ZONES
        for zone, info in ZONES.items():
            assert "country" in info
            assert "lat" in info
            assert "lon" in info
            assert "city" in info

    def test_interconnectors_valid(self):
        from configs.settings import INTERCONNECTORS, ZONE_LIST
        for za, zb in INTERCONNECTORS:
            assert za in ZONE_LIST, f"{za} not in ZONE_LIST"
            assert zb in ZONE_LIST, f"{zb} not in ZONE_LIST"


class TestDatabase:
    def test_init(self, tmp_path, monkeypatch):
        monkeypatch.setattr("configs.settings.DB_PATH", tmp_path / "test.db")
        from src.database import init_database
        init_database()
        assert (tmp_path / "test.db").exists()


class TestKnowledgeGraph:
    def test_graph_creation(self):
        from src.knowledge_graph import NordicEnergyGraph
        kg = NordicEnergyGraph()
        assert kg.num_nodes == 12
        assert kg.edge_index.shape[0] == 2
        assert kg.edge_index.shape[1] > 0

    def test_static_features(self):
        from src.knowledge_graph import NordicEnergyGraph
        kg = NordicEnergyGraph()
        assert kg.static_node_features.shape == (12, 7)

    def test_edge_types(self):
        from src.knowledge_graph import NordicEnergyGraph
        kg = NordicEnergyGraph()
        assert set(np.unique(kg.edge_types)).issubset({0, 1, 2})

    def test_neighbors(self):
        from src.knowledge_graph import NordicEnergyGraph
        kg = NordicEnergyGraph()
        dk1_neighbors = kg.get_zone_neighbors("DK1")
        assert "DK2" in dk1_neighbors
        assert len(dk1_neighbors) >= 2


class TestFeatureEngineering:
    def test_node_feature_columns(self):
        from src.feature_engineering import get_node_feature_columns
        cols = get_node_feature_columns()
        assert len(cols) >= 15
        assert "hour" in cols
        assert "temperature_c" in cols
        assert "hydro_level_pct" in cols

    def test_edge_index(self):
        from src.feature_engineering import build_edge_index
        ei = build_edge_index()
        assert ei.shape[0] == 2
        assert ei.shape[1] > 0
        assert ei.max() < 13

    def test_zone_mapping(self):
        from src.feature_engineering import ZONE_TO_IDX, IDX_TO_ZONE, NUM_ZONES
        assert NUM_ZONES == 12
        assert len(ZONE_TO_IDX) == 12
        for zone, idx in ZONE_TO_IDX.items():
            assert IDX_TO_ZONE[idx] == zone


class TestModel:
    def test_model_forward(self):
        import torch
        from src.model import NordicPriceForecastModel

        model = NordicPriceForecastModel(
            node_feature_dim=22, num_zones=13, seq_length=24,
        )
        x = torch.randn(2, 24, 13, 22)
        ei = torch.randint(0, 13, (2, 40))
        ef = torch.randn(2, 24, 40, 1)
        sf = torch.randn(13, 7)

        out = model(x, ei, ef, sf)
        assert out.shape == (2, 13)

    def test_lstm_model_forward(self):
        import torch
        from src.model import NordicLSTMModel

        model = NordicLSTMModel(
            node_feature_dim=22, num_zones=13, seq_length=24,
        )
        x = torch.randn(2, 24, 13, 22)
        ei = torch.randint(0, 13, (2, 40))
        ef = torch.randn(2, 24, 40, 1)
        sf = torch.randn(13, 7)

        out = model(x, ei, ef, sf)
        assert out.shape == (2, 13)

    def test_model_output_range(self):
        import torch
        from src.model import NordicPriceForecastModel

        model = NordicPriceForecastModel(
            node_feature_dim=22, num_zones=13, seq_length=24,
        )
        x = torch.randn(1, 24, 13, 22)
        ei = torch.randint(0, 13, (2, 40))
        ef = torch.randn(1, 24, 40, 1)
        sf = torch.randn(13, 7)

        with torch.no_grad():
            out = model(x, ei, ef, sf)
        # Output should be finite
        assert torch.isfinite(out).all()


class TestDataset:
    def test_dataset_creation(self):
        from src.dataset import NordicGraphSequenceDataset
        import torch

        num_snapshots = 200
        num_zones = 13
        num_features = 22
        num_edges = 40

        snapshots = []
        for i in range(num_snapshots):
            snapshots.append({
                "node_features": np.random.randn(num_zones, num_features).astype(np.float32),
                "edge_index": np.random.randint(0, num_zones, (2, num_edges)).astype(np.int64),
                "edge_features": np.random.randn(num_edges, 1).astype(np.float32),
                "targets": np.random.randn(num_zones).astype(np.float32),
                "hour_utc": f"2024-01-01 {i:02d}:00:00",
                "zone_mask": np.ones(num_zones, dtype=bool),
            })

        static = np.random.randn(num_zones, 7).astype(np.float32)
        ds = NordicGraphSequenceDataset(snapshots, static, seq_length=24)

        assert len(ds) > 0
        sample = ds[0]
        assert sample["node_features_seq"].shape == (24, 13, 22)
        assert sample["targets"].shape == (13,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
