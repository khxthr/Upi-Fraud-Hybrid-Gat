"""
Graph Features Module for UPI Fraud Detection.
Computes dynamic, leakage-safe graph structural features (node degrees, multi-relational centrality,
shared entity connectivity, transaction neighbourhood statistics, and recent graph activity)
strictly using graph state accumulated prior to each transaction.
"""

from typing import List, Dict, Any, Set, Tuple, Optional
from collections import defaultdict, deque


def parse_global_timestamp(record: Dict[str, Any], index: int = 0) -> float:
    """
    Computes a globally comparable continuous timestamp in seconds from transaction fields.

    Accounts for hour of day (transaction_time_of_day) and within-hour seconds (timestamp_seconds).
    If timestamp_seconds is within-hour seconds (0..3600) and transaction_time_of_day (0..23)
    is available, combines them into continuous day-seconds: (tod * 3600.0 + within_hour_sec).
    If timestamp_seconds already exceeds 3600 (cumulative seconds), uses it directly.
    Falls back gracefully to index if temporal signals are absent or malformed.
    """
    tod_val = record.get("transaction_time_of_day")
    try:
        tod = float(tod_val) if tod_val is not None and tod_val != "" else 0.0
    except (ValueError, TypeError):
        tod = 0.0

    ts_val = record.get("timestamp_seconds")
    if ts_val is not None and ts_val != "":
        try:
            sec = float(ts_val)
            if sec < 3600.0 and tod > 0:
                return tod * 3600.0 + sec
            return sec
        except (ValueError, TypeError):
            pass

    return tod * 3600.0


def transaction_priority_key(record: Dict[str, Any], index: int) -> Tuple[float, int, str]:
    """
    Deterministic sort key for chronological event ordering:
      1. Primary key: Globally comparable timestamp (float)
      2. Secondary tie-breaker: Original sequence index (int) - preserves input order
      3. Tertiary tie-breaker: Transaction ID (str) - strictly deterministic tie-breaker
    """
    ts = parse_global_timestamp(record, index)
    tid = str(record.get("transaction_id", ""))
    return (ts, index, tid)


def _transaction_priority(record: Dict[str, Any], index: int) -> Tuple[float, int, str]:
    """Compatibility alias for transaction_priority_key."""
    return transaction_priority_key(record, index)


class OnlineDynamicGraphTracker:
    """
    Streaming causal dynamic graph feature tracker for real-time and online inference.
    Maintains causal node degrees, multi-relational entity sets, co-occurrence counts,
    and sliding window queues accumulated strictly from past transactions (< t).

    Guarantees:
      - Strictly causal: querying features before updating state guarantees zero lookahead and zero self-inclusion.
      - Handles unseen / cold-start entities gracefully with 0 degree and count defaults.
      - Handles empty graphs without crashing.
      - Maintains sliding window queues for recent activity within the specified time window.
    """

    def __init__(self, recent_activity_window_seconds: float = 1800.0):
        self.recent_activity_window_seconds = float(recent_activity_window_seconds)
        self.reset()

    def reset(self) -> None:
        """Resets all graph tracking states to clean zero state."""
        self.user_degree: Dict[str, int] = defaultdict(int)
        self.merchant_in_degree: Dict[str, int] = defaultdict(int)
        self.device_degree: Dict[str, int] = defaultdict(int)
        self.location_degree: Dict[str, int] = defaultdict(int)

        self.device_users: Dict[str, Set[str]] = defaultdict(set)
        self.merchant_users: Dict[str, Set[str]] = defaultdict(set)
        self.location_users: Dict[str, Set[str]] = defaultdict(set)

        self.user_merchants: Dict[str, Set[str]] = defaultdict(set)
        self.user_devices: Dict[str, Set[str]] = defaultdict(set)
        self.user_locations: Dict[str, Set[str]] = defaultdict(set)

        self.user_merchant_txns: Dict[Tuple[str, str], int] = defaultdict(int)
        self.user_device_txns: Dict[Tuple[str, str], int] = defaultdict(int)
        self.user_location_txns: Dict[Tuple[str, str], int] = defaultdict(int)

        self.user_recent_times: Dict[str, deque] = defaultdict(deque)
        self.merchant_recent_times: Dict[str, deque] = defaultdict(deque)
        self.device_recent_times: Dict[str, deque] = defaultdict(deque)
        self.location_recent_times: Dict[str, deque] = defaultdict(deque)

    def compute_pre_transaction_features(
        self,
        u: str,
        m: str,
        d: str,
        l: str,
        ts_sec: float,
        tid: str = ""
    ) -> Dict[str, Any]:
        """
        Extracts all 17 dynamic graph metrics strictly using state BEFORE this transaction
        updates the graph (strictly causal, zero lookahead, zero self-inclusion).

        Unseen entities naturally yield 0 degree and 0 connected counts.
        """
        u = str(u).strip()
        m = str(m).strip()
        d = str(d).strip()
        l = str(l).strip()

        # 1. Clean expired entries from recent activity sliding windows
        cutoff_time = ts_sec - self.recent_activity_window_seconds
        for queue_map, key in [
            (self.user_recent_times, u),
            (self.merchant_recent_times, m),
            (self.device_recent_times, d),
            (self.location_recent_times, l)
        ]:
            q = queue_map[key]
            while q and q[0] < cutoff_time:
                q.popleft()

        # 2. Extract metrics before state update
        u_deg = self.user_degree.get(u, 0)
        m_deg = self.merchant_in_degree.get(m, 0)
        d_deg = self.device_degree.get(d, 0)
        l_deg = self.location_degree.get(l, 0)

        shared_dev_users = len(self.device_users.get(d, set()))
        merch_conn_users = len(self.merchant_users.get(m, set()))
        loc_conn_users = len(self.location_users.get(l, set()))

        user_conn_merchs = len(self.user_merchants.get(u, set()))
        user_conn_devs = len(self.user_devices.get(u, set()))
        user_conn_locs = len(self.user_locations.get(u, set()))

        um_past = self.user_merchant_txns.get((u, m), 0)
        ud_past = self.user_device_txns.get((u, d), 0)
        ul_past = self.user_location_txns.get((u, l), 0)

        u_recent = len(self.user_recent_times.get(u, []))
        m_recent = len(self.merchant_recent_times.get(m, []))
        d_recent = len(self.device_recent_times.get(d, []))
        l_recent = len(self.location_recent_times.get(l, []))

        return {
            "transaction_id": str(tid),
            "user_graph_degree": u_deg,
            "merchant_graph_in_degree": m_deg,
            "device_graph_degree": d_deg,
            "location_graph_degree": l_deg,
            "shared_device_user_count": shared_dev_users,
            "merchant_connected_users_count": merch_conn_users,
            "location_connected_users_count": loc_conn_users,
            "user_connected_merchants_count": user_conn_merchs,
            "user_connected_devices_count": user_conn_devs,
            "user_connected_locations_count": user_conn_locs,
            "user_merchant_past_transacted_count": um_past,
            "user_device_past_used_count": ud_past,
            "user_location_past_visited_count": ul_past,
            "user_recent_graph_activity_30m": u_recent,
            "merchant_recent_graph_activity_30m": m_recent,
            "device_recent_graph_activity_30m": d_recent,
            "location_recent_graph_activity_30m": l_recent
        }

    def update_state(
        self,
        u: str,
        m: str,
        d: str,
        l: str,
        ts_sec: float
    ) -> None:
        """
        Updates dynamic graph state strictly AFTER features have been computed.
        """
        u = str(u).strip()
        m = str(m).strip()
        d = str(d).strip()
        l = str(l).strip()

        self.user_degree[u] += 3  # (transacted_with, used_device, located_at)
        self.merchant_in_degree[m] += 1
        self.device_degree[d] += 1
        self.location_degree[l] += 1

        self.device_users[d].add(u)
        self.merchant_users[m].add(u)
        self.location_users[l].add(u)

        self.user_merchants[u].add(m)
        self.user_devices[u].add(d)
        self.user_locations[u].add(l)

        self.user_merchant_txns[(u, m)] += 1
        self.user_device_txns[(u, d)] += 1
        self.user_location_txns[(u, l)] += 1

        self.user_recent_times[u].append(ts_sec)
        self.merchant_recent_times[m].append(ts_sec)
        self.device_recent_times[d].append(ts_sec)
        self.location_recent_times[l].append(ts_sec)

    def initialize_from_transactions(
        self,
        transactions: List[Dict[str, Any]],
        cutoff_index: Optional[int] = None
    ) -> None:
        """
        Initializes graph state from a historical transaction sequence in deterministic chronological order.
        """
        self.reset()
        indexed_txns = list(enumerate(transactions))
        ordered_txns = sorted(
            indexed_txns,
            key=lambda item: transaction_priority_key(item[1], item[0])
        )
        if cutoff_index is not None:
            ordered_txns = ordered_txns[:cutoff_index]

        for orig_idx, r in ordered_txns:
            u = str(r["user_id"]).strip()
            m = str(r["merchant_id"]).strip()
            d = str(r["device_id"]).strip()
            l = str(r["location"]).strip()
            ts_sec = parse_global_timestamp(r, orig_idx)
            self.update_state(u, m, d, l, ts_sec)

    def get_summary(self) -> Dict[str, int]:
        """Returns entity counts and graph state overview."""
        return {
            "users": len(self.user_degree),
            "merchants": len(self.merchant_in_degree),
            "devices": len(self.device_degree),
            "locations": len(self.location_degree),
            "user_merchant_pairs": len(self.user_merchant_txns),
            "user_device_pairs": len(self.user_device_txns),
            "user_location_pairs": len(self.user_location_txns)
        }


def compute_dynamic_graph_features(
    transactions: List[Dict[str, Any]],
    recent_activity_window_seconds: float = 1800.0,
    preserve_input_order: bool = False
) -> List[Dict[str, Any]]:
    """
    Computes streaming/dynamic graph structural features for each transaction in causal event order.

    Guarantees:
      1. Zero lookahead: Graph state accumulated strictly from prior events (< t).
      2. Current transaction does not increment its own features.
      3. Explicit zero defaults for unseen entities.
      4. Deterministic tie-breaker for identical timestamps.
      5. Output aligned 1-to-1 with input transactions when preserve_input_order=True.

    Args:
        transactions: List of transaction feature records.
        recent_activity_window_seconds: Time window in seconds for computing recent graph activity.
        preserve_input_order: If True, returns features aligned with original input transaction order.
                             If False (default), returns features sorted chronologically.

    Returns:
        List of dictionaries containing graph structural features for each transaction.
    """
    tracker = OnlineDynamicGraphTracker(recent_activity_window_seconds=recent_activity_window_seconds)
    indexed_transactions = list(enumerate(transactions))
    ordered_transactions = sorted(
        indexed_transactions,
        key=lambda item: transaction_priority_key(item[1], item[0])
    )

    computed_features: List[Tuple[int, Dict[str, Any]]] = []

    for orig_idx, r in ordered_transactions:
        u = str(r["user_id"]).strip()
        m = str(r["merchant_id"]).strip()
        d = str(r["device_id"]).strip()
        l = str(r["location"]).strip()
        tid = str(r.get("transaction_id", ""))
        ts_sec = parse_global_timestamp(r, orig_idx)

        feat = tracker.compute_pre_transaction_features(u, m, d, l, ts_sec, tid=tid)
        computed_features.append((orig_idx, feat))
        tracker.update_state(u, m, d, l, ts_sec)

    if preserve_input_order:
        computed_features.sort(key=lambda item: item[0])

    return [item[1] for item in computed_features]
