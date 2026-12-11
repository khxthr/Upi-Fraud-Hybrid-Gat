"""
Session Node Registry for Dynamic Entity Lifecycle Tracking in UPI Fraud Detection.

This module provides:
  1. Session-scoped tracking of newly observed and established entities across transactions.
  2. Strict causal zero-lookahead: an entity's history becomes available strictly AFTER
     a transaction is completed and committed (never includes current or future transactions).
  3. Explicit lifecycle state transitions:
       - COLD_START: k = 0 prior committed transactions (true zero-history entity)
       - WARMING: 1 <= k < warming_threshold prior transactions (actively accumulating history)
       - ESTABLISHED: k >= warming_threshold prior transactions OR present in static training graph
  4. Stable virtual node index assignment for dynamic session entities.
  5. Deterministic session isolation, reset mechanisms, and thread-safe operations.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


class EntityLifecycleState(str, Enum):
    """Lifecycle states for graph entities in online inference."""
    COLD_START = "COLD_START"
    WARMING = "WARMING"
    ESTABLISHED = "ESTABLISHED"


VALID_ENTITY_TYPES = {"USER", "MERCHANT", "DEVICE", "LOCATION"}


@dataclass
class EntityProfile:
    """Detailed lifecycle tracking profile for an individual entity."""
    entity_type: str
    entity_id: str
    is_static: bool
    virtual_index: int
    committed_transactions: int = 0
    first_seen_timestamp: Optional[float] = None
    last_seen_timestamp: Optional[float] = None
    lifecycle_state: EntityLifecycleState = EntityLifecycleState.COLD_START

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "is_static": self.is_static,
            "virtual_index": self.virtual_index,
            "committed_transactions": self.committed_transactions,
            "first_seen_timestamp": self.first_seen_timestamp,
            "last_seen_timestamp": self.last_seen_timestamp,
            "lifecycle_state": self.lifecycle_state.value,
        }


class SessionNodeRegistry:
    """
    Session-level registry managing node identities, lifecycle transitions,
    and causal history accumulation for online UPI graph inference.
    """

    def __init__(
        self,
        static_node_maps: Optional[Dict[str, Dict[str, int]]] = None,
        warming_threshold: int = 3,
        session_id: Optional[str] = None
    ):
        """
        Initializes the session node registry.

        Args:
            static_node_maps: Optional mapping of entity_type -> {entity_id: static_index}
                              from the pre-trained static graph.
            warming_threshold: Number of committed transactions required to transition
                               from WARMING to ESTABLISHED (default: 3).
            session_id: Optional identifier for session logging and multi-tenant isolation.
        """
        self._lock = threading.RLock()
        self.warming_threshold = max(1, int(warming_threshold))
        self.session_id = str(session_id or "default_session")

        # Static entity mappings
        self.static_node_maps: Dict[str, Dict[str, int]] = {
            k.upper(): dict(v) for k, v in (static_node_maps or {}).items()
        }

        # Session-dynamic registry: entity_type -> {entity_id: EntityProfile}
        self._profiles: Dict[str, Dict[str, EntityProfile]] = {
            t: {} for t in VALID_ENTITY_TYPES
        }

        # Next virtual index per entity type (starts above static index space)
        self._next_virtual_index: Dict[str, int] = {}
        for t in VALID_ENTITY_TYPES:
            static_map = self.static_node_maps.get(t, {})
            max_static = max(static_map.values()) if static_map else -1
            self._next_virtual_index[t] = max_static + 1

        # Causal commit history log for session auditing
        self._commit_log: List[Dict[str, Any]] = []

    def reset(self) -> None:
        """Deterministically resets all dynamic session state while preserving static maps."""
        with self._lock:
            self._profiles = {t: {} for t in VALID_ENTITY_TYPES}
            self._commit_log.clear()
            for t in VALID_ENTITY_TYPES:
                static_map = self.static_node_maps.get(t, {})
                max_static = max(static_map.values()) if static_map else -1
                self._next_virtual_index[t] = max_static + 1

    def _normalize(self, entity_type: str, entity_id: Any) -> Tuple[str, str]:
        t = str(entity_type).strip().upper()
        if t not in VALID_ENTITY_TYPES:
            raise ValueError(f"Invalid entity type '{entity_type}'. Must be one of {sorted(VALID_ENTITY_TYPES)}")
        i = str(entity_id).strip()
        return t, i

    def resolve_node_index(self, entity_type: str, entity_id: Any) -> Tuple[int, bool, bool]:
        """
        Resolves entity to its node index, static presence, and cold-start status.
        Thread-safe and strictly causal (does NOT increment transaction counts).

        Returns:
            Tuple of (node_index, is_static, is_cold_start)
        """
        t, i = self._normalize(entity_type, entity_id)

        with self._lock:
            # 1. Check static training graph presence
            static_map = self.static_node_maps.get(t, {})
            if i in static_map:
                return static_map[i], True, False

            # 2. Check dynamic session presence
            if i in self._profiles[t]:
                profile = self._profiles[t][i]
                is_cold = (profile.committed_transactions == 0)
                return profile.virtual_index, False, is_cold

            # 3. Newly encountered novel entity: register as COLD_START
            v_idx = self._next_virtual_index[t]
            self._next_virtual_index[t] += 1

            profile = EntityProfile(
                entity_type=t,
                entity_id=i,
                is_static=False,
                virtual_index=v_idx,
                committed_transactions=0,
                first_seen_timestamp=None,
                last_seen_timestamp=None,
                lifecycle_state=EntityLifecycleState.COLD_START
            )
            self._profiles[t][i] = profile
            return v_idx, False, True

    def is_cold_start(self, entity_type: str, entity_id: Any) -> bool:
        """
        Returns True strictly if entity has 0 prior committed transactions
        (and is absent from the static pre-trained graph).
        """
        _, _, is_cold = self.resolve_node_index(entity_type, entity_id)
        return is_cold

    def get_lifecycle_state(self, entity_type: str, entity_id: Any) -> EntityLifecycleState:
        """Returns the current lifecycle state of an entity strictly before the current transaction."""
        t, i = self._normalize(entity_type, entity_id)

        with self._lock:
            # Static entities with pre-trained history are ESTABLISHED
            if i in self.static_node_maps.get(t, {}):
                return EntityLifecycleState.ESTABLISHED

            if i in self._profiles[t]:
                return self._profiles[t][i].lifecycle_state

            # If not yet registered, it is COLD_START
            return EntityLifecycleState.COLD_START

    def get_entity_profile(self, entity_type: str, entity_id: Any) -> EntityProfile:
        """Retrieves or registers the EntityProfile for an entity."""
        t, i = self._normalize(entity_type, entity_id)
        with self._lock:
            self.resolve_node_index(t, i)
            if i in self.static_node_maps.get(t, {}):
                s_idx = self.static_node_maps[t][i]
                return EntityProfile(
                    entity_type=t,
                    entity_id=i,
                    is_static=True,
                    virtual_index=s_idx,
                    committed_transactions=100,  # Established static history proxy
                    first_seen_timestamp=0.0,
                    last_seen_timestamp=1600000000.0,
                    lifecycle_state=EntityLifecycleState.ESTABLISHED
                )
            return self._profiles[t][i]

    def commit_transaction(
        self,
        user_id: Any,
        merchant_id: Any,
        device_id: Any,
        location: Any,
        timestamp_seconds: float,
        transaction_id: str = ""
    ) -> None:
        """
        Commits a processed transaction into session history.
        Enforces strict causal ordering: history becomes visible only after this call.

        Updates:
          - Committed transaction count (k += 1)
          - Timestamps (first_seen, last_seen)
          - Lifecycle transitions (COLD_START -> WARMING -> ESTABLISHED)
        """
        ts = float(timestamp_seconds)
        tid = str(transaction_id).strip()

        entities = [
            ("USER", user_id),
            ("MERCHANT", merchant_id),
            ("DEVICE", device_id),
            ("LOCATION", location),
        ]

        with self._lock:
            for t, raw_id in entities:
                norm_t, norm_id = self._normalize(t, raw_id)
                # Ensure entity is registered
                self.resolve_node_index(norm_t, norm_id)

                # Update dynamic profile if not static
                if norm_id not in self.static_node_maps.get(norm_t, {}):
                    profile = self._profiles[norm_t][norm_id]
                    if profile.first_seen_timestamp is None:
                        profile.first_seen_timestamp = ts
                    profile.last_seen_timestamp = ts
                    profile.committed_transactions += 1

                    # Lifecycle state transition logic
                    k = profile.committed_transactions
                    if k == 0:
                        profile.lifecycle_state = EntityLifecycleState.COLD_START
                    elif k < self.warming_threshold:
                        profile.lifecycle_state = EntityLifecycleState.WARMING
                    else:
                        profile.lifecycle_state = EntityLifecycleState.ESTABLISHED

            self._commit_log.append({
                "transaction_id": tid,
                "timestamp_seconds": ts,
                "user_id": str(user_id),
                "merchant_id": str(merchant_id),
                "device_id": str(device_id),
                "location": str(location),
            })

    def get_session_statistics(self) -> Dict[str, Any]:
        """Returns comprehensive session metrics and entity lifecycle distributions."""
        with self._lock:
            stats: Dict[str, Any] = {
                "session_id": self.session_id,
                "total_committed_transactions": len(self._commit_log),
                "entity_counts": {},
                "lifecycle_distribution": {
                    "COLD_START": 0,
                    "WARMING": 0,
                    "ESTABLISHED": 0,
                }
            }

            for t in VALID_ENTITY_TYPES:
                dynamic_count = len(self._profiles[t])
                static_count = len(self.static_node_maps.get(t, {}))
                stats["entity_counts"][t] = {
                    "static_count": static_count,
                    "dynamic_count": dynamic_count,
                    "total_active": static_count + dynamic_count,
                }
                for profile in self._profiles[t].values():
                    stats["lifecycle_distribution"][profile.lifecycle_state.value] += 1

            return stats
