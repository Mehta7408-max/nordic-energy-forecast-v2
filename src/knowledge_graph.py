"""
knowledge_graph.py — Nordic Energy Knowledge Graph.

Defines the ontology (schema) and builds the knowledge graph:
- Zone nodes with static + dynamic attributes
- Interconnector edges with flow data
- Country grouping relationships
- Hydro dependency relationships

This module converts domain knowledge into a structured graph
that the GNN can learn from.
"""

import numpy as np
from typing import Dict, List, Tuple

from configs.settings import ZONES, ZONE_LIST, INTERCONNECTORS


# ── Ontology Definition ───────────────────────────────────────────
# What types of entities and relationships exist in our domain?

ENTITY_TYPES = {
    "bidding_zone": {
        "description": "A price area in the Nordic electricity market",
        "static_attrs": ["country", "latitude", "longitude", "has_hydro"],
        "dynamic_attrs": ["price_eur", "temperature_c", "wind_speed_ms",
                         "cloud_cover_pct", "humidity_pct", "hydro_level_pct"],
    },
}

RELATION_TYPES = {
    "interconnected_with": {
        "description": "Physical power transmission link between two zones",
        "attrs": ["flow_mw"],
        "bidirectional": True,
    },
    "same_country": {
        "description": "Two zones belong to the same country",
        "attrs": [],
        "bidirectional": True,
    },
    "hydro_dependency": {
        "description": "Zone price is influenced by hydro reservoir in another zone",
        "attrs": ["dependency_weight"],
        "bidirectional": False,
    },
}


class NordicEnergyGraph:
    """
    Knowledge graph for the Nordic electricity market.

    Think of it as a structured "map" that encodes:
    1. Which zones exist and their properties
    2. How zones are physically connected (cables/lines)
    3. Which zones are in the same country (shared regulation)
    4. Which zones depend on Norwegian hydro

    The GNN uses this structure to learn spatial patterns.
    """

    def __init__(self):
        self.zones = ZONE_LIST
        self.zone_to_idx = {z: i for i, z in enumerate(self.zones)}
        self.num_nodes = len(self.zones)

        # Build all edge types
        self.interconnector_edges = self._build_interconnector_edges()
        self.country_edges = self._build_country_edges()
        self.hydro_edges = self._build_hydro_dependency_edges()

        # Combined edge index (all relationship types)
        self.edge_index, self.edge_types = self._build_combined_edges()

        # Static node features (don't change over time)
        self.static_node_features = self._build_static_features()

    def _build_interconnector_edges(self) -> List[Tuple[int, int]]:
        """Build edges from physical interconnectors (bidirectional)."""
        edges = []
        for za, zb in INTERCONNECTORS:
            if za in self.zone_to_idx and zb in self.zone_to_idx:
                i, j = self.zone_to_idx[za], self.zone_to_idx[zb]
                edges.append((i, j))
                edges.append((j, i))
        return edges

    def _build_country_edges(self) -> List[Tuple[int, int]]:
        """Build edges between zones in the same country."""
        edges = []
        country_zones: Dict[str, List[int]] = {}

        for zone in self.zones:
            country = ZONES[zone]["country"]
            idx = self.zone_to_idx[zone]
            if country not in country_zones:
                country_zones[country] = []
            country_zones[country].append(idx)

        for country, indices in country_zones.items():
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    edges.append((indices[i], indices[j]))
                    edges.append((indices[j], indices[i]))

        return edges

    def _build_hydro_dependency_edges(self) -> List[Tuple[int, int]]:
        """
        Build edges from Norwegian hydro zones to price-dependent zones.

        Key insight: Norwegian hydro production affects prices in
        connected zones (especially DK1, DK2, SE3, SE4).
        """
        hydro_zones = ["NO1", "NO2", "NO3", "NO4", "NO5"]
        dependent_zones = ["DK1", "DK2", "SE3", "SE4", "FI"]

        edges = []
        for hz in hydro_zones:
            if hz not in self.zone_to_idx:
                continue
            hi = self.zone_to_idx[hz]
            for dz in dependent_zones:
                if dz not in self.zone_to_idx:
                    continue
                di = self.zone_to_idx[dz]
                edges.append((hi, di))  # hydro zone → dependent zone

        return edges

    def _build_combined_edges(self) -> Tuple[np.ndarray, np.ndarray]:
        """Combine all edge types into a single edge index with type labels."""
        all_edges = []
        all_types = []

        for e in self.interconnector_edges:
            all_edges.append(e)
            all_types.append(0)  # type 0 = interconnector

        for e in self.country_edges:
            all_edges.append(e)
            all_types.append(1)  # type 1 = same country

        for e in self.hydro_edges:
            all_edges.append(e)
            all_types.append(2)  # type 2 = hydro dependency

        # Deduplicate (keep first occurrence's type)
        seen = {}
        unique_edges = []
        unique_types = []
        for e, t in zip(all_edges, all_types):
            if e not in seen:
                seen[e] = True
                unique_edges.append(e)
                unique_types.append(t)

        edge_index = np.array(unique_edges, dtype=np.int64).T  # (2, num_edges)
        edge_types = np.array(unique_types, dtype=np.int64)

        return edge_index, edge_types

    def _build_static_features(self) -> np.ndarray:
        """
        Build static node features that don't change over time.

        Features per zone:
        - latitude (normalized)
        - longitude (normalized)
        - has_hydro (binary)
        - country_dk, country_no, country_se, country_fi (one-hot)
        """
        features = []
        for zone in self.zones:
            info = ZONES[zone]
            lat_norm = (info["lat"] - 55) / 15  # normalize ~55-70 range
            lon_norm = (info["lon"] - 5) / 20   # normalize ~5-25 range
            has_hydro = 1.0 if zone.startswith("NO") else 0.0

            # One-hot country
            country_dk = 1.0 if info["country"] == "DK" else 0.0
            country_no = 1.0 if info["country"] == "NO" else 0.0
            country_se = 1.0 if info["country"] == "SE" else 0.0
            country_fi = 1.0 if info["country"] == "FI" else 0.0

            features.append([
                lat_norm, lon_norm, has_hydro,
                country_dk, country_no, country_se, country_fi,
            ])

        return np.array(features, dtype=np.float32)

    def get_summary(self) -> dict:
        """Return a summary of the knowledge graph."""
        return {
            "num_zones": self.num_nodes,
            "num_interconnector_edges": len(self.interconnector_edges),
            "num_country_edges": len(self.country_edges),
            "num_hydro_edges": len(self.hydro_edges),
            "total_edges": self.edge_index.shape[1],
            "edge_index_shape": self.edge_index.shape,
            "static_feature_dim": self.static_node_features.shape[1],
            "edge_types": {"0": "interconnector", "1": "same_country", "2": "hydro_dependency"},
        }

    def print_summary(self):
        """Print a human-readable summary."""
        s = self.get_summary()
        print("\n📊 Nordic Energy Knowledge Graph Summary")
        print(f"  Zones (nodes):           {s['num_zones']}")
        print(f"  Interconnector edges:    {s['num_interconnector_edges']}")
        print(f"  Same-country edges:      {s['num_country_edges']}")
        print(f"  Hydro dependency edges:  {s['num_hydro_edges']}")
        print(f"  Total directed edges:    {s['total_edges']}")
        print(f"  Static feature dim:      {s['static_feature_dim']}")
        print(f"  Edge index shape:        {s['edge_index_shape']}")

    def get_zone_neighbors(self, zone: str) -> List[str]:
        """Get directly connected zones (interconnectors only)."""
        if zone not in self.zone_to_idx:
            return []
        idx = self.zone_to_idx[zone]
        neighbors = []
        for za, zb in INTERCONNECTORS:
            if za == zone:
                neighbors.append(zb)
            elif zb == zone:
                neighbors.append(za)
        return sorted(set(neighbors))


if __name__ == "__main__":
    kg = NordicEnergyGraph()
    kg.print_summary()

    print("\n🔗 Zone connectivity:")
    for zone in ZONE_LIST:
        neighbors = kg.get_zone_neighbors(zone)
        print(f"  {zone} → {', '.join(neighbors)}")
