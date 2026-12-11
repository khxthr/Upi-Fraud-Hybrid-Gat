"""
Temporal Dynamic Graph Manager for UPI Payments.
Handles sequential graph state transitions, chronological edge additions,
and temporal snapshot partitioning for dynamic graph neural networks.
"""

from typing import List, Dict, Any, Tuple, Optional, Set
from collections import defaultdict


class DynamicUPIGraph:
    """
    Maintains an evolving multi-relational graph of UPI transactions,
    enabling time-bounded snapshot retrieval and online graph updates.
    """

    def __init__(self):
        self.users: Dict[str, int] = {}
        self.merchants: Dict[str, int] = {}
        self.devices: Dict[str, int] = {}
        self.locations: Dict[str, int] = {}

        self.user_merchant_edges: List[Dict[str, Any]] = []
        self.user_device_edges: List[Dict[str, Any]] = []
        self.user_location_edges: List[Dict[str, Any]] = []

        # Adjacency structures
        self.user_neighbors: Dict[str, Set[str]] = defaultdict(set)
        self.merchant_neighbors: Dict[str, Set[str]] = defaultdict(set)
        self.device_neighbors: Dict[str, Set[str]] = defaultdict(set)
        self.location_neighbors: Dict[str, Set[str]] = defaultdict(set)

    def add_transaction_event(self, transaction: Dict[str, Any]) -> None:
        """Adds a single transaction event into the evolving graph state."""
        u = transaction["user_id"]
        m = transaction["merchant_id"]
        d = transaction["device_id"]
        l = transaction["location"]
        tid = transaction["transaction_id"]
        tod = float(transaction.get("transaction_time_of_day", 0.0))
        ts = float(transaction.get("timestamp_seconds", tod * 3600.0))
        amt = float(transaction["amount"])

        if u not in self.users:
            self.users[u] = len(self.users)
        if m not in self.merchants:
            self.merchants[m] = len(self.merchants)
        if d not in self.devices:
            self.devices[d] = len(self.devices)
        if l not in self.locations:
            self.locations[l] = len(self.locations)

        self.user_merchant_edges.append({
            "source": self.users[u],
            "target": self.merchants[m],
            "source_id": u,
            "target_id": m,
            "transaction_id": tid,
            "timestamp_seconds": ts,
            "amount": amt
        })

        self.user_device_edges.append({
            "source": self.users[u],
            "target": self.devices[d],
            "source_id": u,
            "target_id": d,
            "transaction_id": tid,
            "timestamp_seconds": ts,
            "amount": amt
        })

        self.user_location_edges.append({
            "source": self.users[u],
            "target": self.locations[l],
            "source_id": u,
            "target_id": l,
            "transaction_id": tid,
            "timestamp_seconds": ts,
            "amount": amt
        })

        self.user_neighbors[u].add(m)
        self.user_neighbors[u].add(d)
        self.user_neighbors[u].add(l)
        self.merchant_neighbors[m].add(u)
        self.device_neighbors[d].add(u)
        self.location_neighbors[l].add(u)

    def get_summary(self) -> Dict[str, int]:
        """Returns summary node and edge counts of current graph state."""
        return {
            "users": len(self.users),
            "merchants": len(self.merchants),
            "devices": len(self.devices),
            "locations": len(self.locations),
            "total_nodes": len(self.users) + len(self.merchants) + len(self.devices) + len(self.locations),
            "user_merchant_edges": len(self.user_merchant_edges),
            "user_device_edges": len(self.user_device_edges),
            "user_location_edges": len(self.user_location_edges),
            "total_edges": len(self.user_merchant_edges) + len(self.user_device_edges) + len(self.user_location_edges)
        }
