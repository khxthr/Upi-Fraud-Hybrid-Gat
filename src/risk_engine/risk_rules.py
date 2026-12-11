"""
Risk Rules Module for UPI Fraud Detection Engine.
Implements modular, transparent, and explainable heuristic rule evaluators across
Transaction, Temporal/Behavioral, Graph Topology, and Device/Location risk dimensions.
Strictly operates on observable features without using target labels or leaky surrogates.
"""

from typing import Dict, Any, List, Tuple


class RuleResult:
    """Encapsulates metadata for a single triggered risk rule."""
    def __init__(
        self,
        rule_id: str,
        category: str,
        description: str,
        observed_value: Any,
        threshold: Any,
        points_added: float
    ):
        self.rule_id = rule_id
        self.category = category
        self.description = description
        self.observed_value = observed_value
        self.threshold = threshold
        self.points_added = points_added

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "description": self.description,
            "observed_value": self.observed_value,
            "threshold": self.threshold,
            "points_added": round(self.points_added, 2)
        }


def evaluate_transaction_risk(
    transaction: Dict[str, Any],
    thresholds: Dict[str, Any]
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Evaluates observable transaction-level characteristics (amount, urgency, attempts, velocity).

    Args:
        transaction: Dictionary of transaction features.
        thresholds: Dictionary of configurable rule thresholds.

    Returns:
        Tuple of (clamped transaction_risk_score [0, 100], list of triggered rule metadata dicts).
    """
    score = 0.0
    triggered: List[Dict[str, Any]] = []

    high_amt = thresholds.get("high_amount_inr", 50000.0)
    mod_amt = thresholds.get("moderate_amount_inr", 20000.0)

    amount = float(transaction.get("amount", 0.0))
    roundness = float(transaction.get("request_amount_roundness", 0.0))
    is_collect = float(transaction.get("is_collection_request", 0.0))
    urgent_kw = float(transaction.get("has_urgent_keywords", 0.0))
    accept_rate = float(transaction.get("request_acceptance_rate", 1.0))
    auth_attempts = float(transaction.get("authentication_attempts", transaction.get("authentication_attempt_count", 1.0)))
    failed_txns = float(transaction.get("failed_transaction_count", 0.0))
    velocity = float(transaction.get("transaction_velocity", 0.0))
    time_pressure = float(transaction.get("time_pressure_indicators", 0.0))

    # 1. Extreme Amount
    if amount >= high_amt:
        pts = 30.0
        score += pts
        triggered.append(RuleResult(
            "RULE_TXN_AMOUNT_CRITICAL", "TRANSACTION",
            f"Transaction amount ₹{amount:,.2f} exceeds critical threshold of ₹{high_amt:,.2f}",
            amount, high_amt, pts
        ).to_dict())
    elif amount >= mod_amt:
        pts = 15.0
        score += pts
        triggered.append(RuleResult(
            "RULE_TXN_AMOUNT_ELEVATED", "TRANSACTION",
            f"Transaction amount ₹{amount:,.2f} exceeds moderate threshold of ₹{mod_amt:,.2f}",
            amount, mod_amt, pts
        ).to_dict())

    # 2. Round Amount Pattern on High Value
    if roundness >= 0.8 and amount >= 5000.0:
        pts = 15.0
        score += pts
        triggered.append(RuleResult(
            "RULE_TXN_AMOUNT_ROUNDNESS", "TRANSACTION",
            f"High-value payment has suspicious integer roundness index {roundness:.2f}",
            roundness, 0.8, pts
        ).to_dict())

    # 3. Collection / Collect Request Vector
    if is_collect == 1.0:
        pts = 20.0
        score += pts
        triggered.append(RuleResult(
            "RULE_TXN_COLLECT_REQUEST", "TRANSACTION",
            "Inbound UPI Collect Request / Pull Payment initiated by counterparty",
            1.0, 1.0, pts
        ).to_dict())

    # 4. Social Engineering / Urgent Keywords
    if urgent_kw == 1.0:
        pts = 20.0
        score += pts
        triggered.append(RuleResult(
            "RULE_TXN_URGENT_KEYWORDS", "TRANSACTION",
            "Urgency / social engineering keywords detected in payment request description",
            1.0, 1.0, pts
        ).to_dict())

    # 5. Low Counterparty Historical Acceptance Rate
    if is_collect == 1.0 and accept_rate <= 0.20:
        pts = 15.0
        score += pts
        triggered.append(RuleResult(
            "RULE_TXN_LOW_ACCEPTANCE_RATE", "TRANSACTION",
            f"Requester counterparty has very low historical payment acceptance rate ({accept_rate*100:.1f}%)",
            accept_rate, 0.20, pts
        ).to_dict())

    # 6. Multiple Authentication Trials / Failures
    if auth_attempts >= 3.0:
        pts = 20.0
        score += pts
        triggered.append(RuleResult(
            "RULE_TXN_MULTIPLE_AUTH_ATTEMPTS", "TRANSACTION",
            f"Multiple authentication attempts ({int(auth_attempts)}) recorded for transaction",
            auth_attempts, 3.0, pts
        ).to_dict())

    # 7. Recent Failed Transactions History
    if failed_txns >= 2.0:
        pts = 20.0
        score += pts
        triggered.append(RuleResult(
            "RULE_TXN_RECENT_FAILURES", "TRANSACTION",
            f"User account has {int(failed_txns)} recently failed transaction attempts",
            failed_txns, 2.0, pts
        ).to_dict())

    # 8. High Transaction Velocity Score
    if velocity >= 3.0:
        pts = 20.0
        score += pts
        triggered.append(RuleResult(
            "RULE_TXN_HIGH_VELOCITY", "TRANSACTION",
            f"Instantaneous transaction velocity index is elevated ({velocity:.1f})",
            velocity, 3.0, pts
        ).to_dict())

    # 9. Time Pressure Urgency Indicators
    if time_pressure >= 2.0:
        pts = 15.0
        score += pts
        triggered.append(RuleResult(
            "RULE_TXN_TIME_PRESSURE", "TRANSACTION",
            f"Multiple time pressure / countdown signals ({int(time_pressure)}) observed in payment flow",
            time_pressure, 2.0, pts
        ).to_dict())

    return min(100.0, max(0.0, score)), triggered


def evaluate_behavioral_risk(
    transaction: Dict[str, Any],
    thresholds: Dict[str, Any]
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Evaluates temporal and behavioral deviations from user historical baseline.

    Args:
        transaction: Dictionary of transaction features.
        thresholds: Dictionary of configurable rule thresholds.

    Returns:
        Tuple of (clamped behavioral_risk_score [0, 100], list of triggered rule metadata dicts).
    """
    score = 0.0
    triggered: List[Dict[str, Any]] = []

    high_z = thresholds.get("high_zscore_deviation", 3.0)
    mod_z = thresholds.get("moderate_zscore_deviation", 2.0)
    rapid_sec = thresholds.get("rapid_transaction_seconds", 60.0)

    z_dev = float(transaction.get("amount_deviation_from_user_mean", 0.0))
    ratio_mean = float(transaction.get("amount_to_historical_mean_ratio", 1.0))
    time_since = float(transaction.get("time_since_last_transaction", -1.0))
    rapid_flag = float(transaction.get("rapid_transaction_flag", 0.0))
    is_night = float(transaction.get("is_night_transaction", 0.0))
    input_consist = float(transaction.get("input_timing_consistency", 1.0))
    pause_patt = float(transaction.get("input_pause_patterns", 0.0))
    pasted_pin = float(transaction.get("pin_entry_pasted", 0.0))
    app_switches = float(transaction.get("app_switching_frequency", 0.0))
    link_time = float(transaction.get("time_between_link_click_and_transaction", -1.0))

    # 1. Amount Z-Score Deviation from User Mean
    if z_dev >= high_z:
        pts = 30.0
        score += pts
        triggered.append(RuleResult(
            "RULE_BEH_AMOUNT_ZSCORE_CRITICAL", "BEHAVIORAL",
            f"Transaction amount deviates by {z_dev:.2f} standard deviations from user's historical mean",
            z_dev, high_z, pts
        ).to_dict())
    elif z_dev >= mod_z:
        pts = 15.0
        score += pts
        triggered.append(RuleResult(
            "RULE_BEH_AMOUNT_ZSCORE_ELEVATED", "BEHAVIORAL",
            f"Transaction amount deviates by {z_dev:.2f} standard deviations from user's historical mean",
            z_dev, mod_z, pts
        ).to_dict())

    # 2. Ratio of Amount to Historical Mean
    if ratio_mean >= 3.0:
        pts = 25.0
        score += pts
        triggered.append(RuleResult(
            "RULE_BEH_AMOUNT_HISTORICAL_SPIKE", "BEHAVIORAL",
            f"Amount is {ratio_mean:.1f}x higher than user's historical average payment amount",
            ratio_mean, 3.0, pts
        ).to_dict())

    # 3. Rapid Transaction Burst (<60s)
    if rapid_flag == 1.0 or (0.0 <= time_since <= rapid_sec):
        pts = 25.0
        score += pts
        actual_val = time_since if time_since >= 0 else 0.0
        triggered.append(RuleResult(
            "RULE_BEH_RAPID_TXN_BURST", "BEHAVIORAL",
            f"Rapid successive transaction executed {actual_val:.1f}s after previous payment",
            actual_val, rapid_sec, pts
        ).to_dict())

    # 4. Night-Time Anomaly
    if is_night == 1.0:
        pts = 15.0
        score += pts
        tod = float(transaction.get("transaction_time_of_day", 0.0))
        triggered.append(RuleResult(
            "RULE_BEH_NIGHT_TRANSACTION", "BEHAVIORAL",
            f"Transaction initiated during high-risk overnight hours ({int(tod):02d}:00)",
            tod, "23:00-05:00", pts
        ).to_dict())

    # 5. Keystroke & Input Timing Consistency Anomaly
    if 0.0 < input_consist <= thresholds.get("low_input_consistency_score", 0.3):
        pts = 15.0
        score += pts
        triggered.append(RuleResult(
            "RULE_BEH_INPUT_TIMING_ANOMALY", "BEHAVIORAL",
            f"Biometric typing rhythm shows low timing consistency ({input_consist:.2f})",
            input_consist, 0.3, pts
        ).to_dict())

    # 6. Inter-keystroke Pause / Hesitation Anomaly
    if pause_patt >= thresholds.get("high_input_pause_score", 3.0):
        pts = 10.0
        score += pts
        triggered.append(RuleResult(
            "RULE_BEH_INPUT_PAUSE_ANOMALY", "BEHAVIORAL",
            f"Abnormal hesitation / pause patterns ({pause_patt:.2f}) detected during credential input",
            pause_patt, 3.0, pts
        ).to_dict())

    # 7. Pasted PIN Entry
    if pasted_pin == 1.0:
        pts = 20.0
        score += pts
        triggered.append(RuleResult(
            "RULE_BEH_PIN_ENTRY_PASTED", "BEHAVIORAL",
            "UPI PIN was pasted from clipboard rather than entered via standard secure touch keypad",
            1.0, 1.0, pts
        ).to_dict())

    # 8. Excessive App Switching
    if app_switches >= 3.0:
        pts = 10.0
        score += pts
        triggered.append(RuleResult(
            "RULE_BEH_APP_SWITCHING_BURST", "BEHAVIORAL",
            f"Frequent app-switching ({int(app_switches)} events) detected during payment session",
            app_switches, 3.0, pts
        ).to_dict())

    # 9. Rapid Link Click to Payment
    if 0.0 <= link_time <= 5.0:
        pts = 15.0
        score += pts
        triggered.append(RuleResult(
            "RULE_BEH_RAPID_LINK_TO_PAYMENT", "BEHAVIORAL",
            f"Instantaneous checkout ({link_time:.1f}s) following external link click",
            link_time, 5.0, pts
        ).to_dict())

    return min(100.0, max(0.0, score)), triggered


def evaluate_graph_risk(
    transaction: Dict[str, Any],
    dynamic_graph_features: Dict[str, Any],
    thresholds: Dict[str, Any]
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Evaluates dynamic graph structural risk (device farming, multi-user hubs, burst activity).

    Args:
        transaction: Transaction feature dictionary.
        dynamic_graph_features: Dynamic graph features computed strictly prior to current transaction.
        thresholds: Dictionary of configurable rule thresholds.

    Returns:
        Tuple of (clamped graph_risk_score [0, 100], list of triggered rule metadata dicts).
    """
    score = 0.0
    triggered: List[Dict[str, Any]] = []

    high_dev_users = thresholds.get("high_shared_device_users", 3)
    crit_dev_users = thresholds.get("critical_shared_device_users", 5)
    high_recent_act = thresholds.get("high_recent_graph_activity", 5)

    # Dynamic graph metrics (defaulting gracefully if not available)
    shared_dev_users = float(dynamic_graph_features.get("shared_device_user_count", transaction.get("shared_device_user_count", 0.0)))
    u_recent = float(dynamic_graph_features.get("user_recent_graph_activity_30m", transaction.get("user_recent_graph_activity_30m", 0.0)))
    d_recent = float(dynamic_graph_features.get("device_recent_graph_activity_30m", transaction.get("device_recent_graph_activity_30m", 0.0)))
    m_recent = float(dynamic_graph_features.get("merchant_recent_graph_activity_30m", transaction.get("merchant_recent_graph_activity_30m", 0.0)))
    um_past = float(dynamic_graph_features.get("user_merchant_past_transacted_count", transaction.get("user_merchant_past_transacted_count", 0.0)))
    d_deg = float(dynamic_graph_features.get("device_graph_degree", transaction.get("device_graph_degree", 0.0)))
    m_users = float(dynamic_graph_features.get("merchant_connected_users_count", transaction.get("merchant_connected_users_count", 0.0)))

    amount = float(transaction.get("amount", 0.0))

    # 1. Device Farming / Multi-User Device Anomaly
    if shared_dev_users >= crit_dev_users:
        pts = 35.0
        score += pts
        triggered.append(RuleResult(
            "RULE_GRAPH_DEVICE_FARMING_CRITICAL", "GRAPH",
            f"Critical device-sharing detected: {int(shared_dev_users)} distinct users have transacted from this device",
            shared_dev_users, crit_dev_users, pts
        ).to_dict())
    elif shared_dev_users >= high_dev_users:
        pts = 20.0
        score += pts
        triggered.append(RuleResult(
            "RULE_GRAPH_DEVICE_FARMING_ELEVATED", "GRAPH",
            f"Multiple users ({int(shared_dev_users)}) observed sharing the same device hardware",
            shared_dev_users, high_dev_users, pts
        ).to_dict())

    # 2. User Graph Activity Burst within 30m
    if u_recent >= high_recent_act:
        pts = 25.0
        score += pts
        triggered.append(RuleResult(
            "RULE_GRAPH_USER_BURST_ACTIVITY", "GRAPH",
            f"User triggered {int(u_recent)} graph transactions in the preceding 30-minute window",
            u_recent, high_recent_act, pts
        ).to_dict())

    # 3. Device Graph Activity Burst within 30m
    if d_recent >= high_recent_act:
        pts = 25.0
        score += pts
        triggered.append(RuleResult(
            "RULE_GRAPH_DEVICE_BURST_ACTIVITY", "GRAPH",
            f"Device processed {int(d_recent)} transactions across accounts in the preceding 30-minute window",
            d_recent, high_recent_act, pts
        ).to_dict())

    # 4. Merchant Activity Burst within 30m
    if m_recent >= 10.0:
        pts = 15.0
        score += pts
        triggered.append(RuleResult(
            "RULE_GRAPH_MERCHANT_BURST_ACTIVITY", "GRAPH",
            f"Merchant received high inbound transaction burst ({int(m_recent)} events in 30 mins)",
            m_recent, 10.0, pts
        ).to_dict())

    # 5. First-Time User-Merchant Link on High Value
    if um_past == 0.0 and amount >= 5000.0:
        pts = 10.0
        score += pts
        triggered.append(RuleResult(
            "RULE_GRAPH_FIRST_USER_MERCHANT_LINK", "GRAPH",
            f"First-time payment to merchant on high-value transfer (₹{amount:,.2f})",
            um_past, 1.0, pts
        ).to_dict())

    # 6. High Device Node In-Degree
    if d_deg >= 10.0:
        pts = 15.0
        score += pts
        triggered.append(RuleResult(
            "RULE_GRAPH_HIGH_DEGREE_DEVICE", "GRAPH",
            f"Device has elevated cumulative transaction degree ({int(d_deg)})",
            d_deg, 10.0, pts
        ).to_dict())

    return min(100.0, max(0.0, score)), triggered


def evaluate_device_location_risk(
    transaction: Dict[str, Any],
    thresholds: Dict[str, Any]
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Evaluates device integrity, IP consistency, and geolocation disparity risk.

    Args:
        transaction: Transaction feature dictionary.
        thresholds: Dictionary of configurable rule thresholds.

    Returns:
        Tuple of (clamped device_location_risk_score [0, 100], list of triggered rule metadata dicts).
    """
    score = 0.0
    triggered: List[Dict[str, Any]] = []

    high_geo = thresholds.get("high_geographic_disparity_km", 100.0)
    crit_geo = thresholds.get("critical_geographic_disparity_km", 200.0)

    new_dev = float(transaction.get("is_new_device_for_user", 0.0))
    new_loc = float(transaction.get("is_new_location_for_user", 0.0))
    unusual_dev = float(transaction.get("unusual_device_flag", 0.0))
    unusual_ip = float(transaction.get("unusual_ip_flag", 0.0))
    unusual_loc = float(transaction.get("unusual_location_flag", 0.0))
    geo_disp = float(transaction.get("geographic_disparity", 0.0))
    geo_ip_disp = float(transaction.get("geographic_location_vs_ip", 0.0))
    otp_device_consist = float(transaction.get("otp_request_device_consistency", 1.0))
    screen_mirror = float(transaction.get("screen_mirroring_installed", transaction.get("screen_sharing_detected", 0.0)))

    # 1. New Device for User
    if new_dev == 1.0:
        pts = 25.0
        score += pts
        triggered.append(RuleResult(
            "RULE_DEV_NEW_DEVICE_FOR_USER", "DEVICE_LOCATION",
            "Payment initiated from a previously unseen device hardware ID for this user",
            1.0, 1.0, pts
        ).to_dict())

    # 2. New Geolocation for User
    if new_loc == 1.0:
        pts = 20.0
        score += pts
        triggered.append(RuleResult(
            "RULE_DEV_NEW_LOCATION_FOR_USER", "DEVICE_LOCATION",
            "Payment initiated from a previously unvisited geolocation for this user",
            1.0, 1.0, pts
        ).to_dict())

    # 3. Hardware/Device Anomaly Flag
    if unusual_dev == 1.0:
        pts = 25.0
        score += pts
        triggered.append(RuleResult(
            "RULE_DEV_UNUSUAL_DEVICE_FLAG", "DEVICE_LOCATION",
            "Device telemetry indicates hardware spoofing / emulator / rooted environment",
            1.0, 1.0, pts
        ).to_dict())

    # 4. IP / Network Anomaly Flag
    if unusual_ip == 1.0:
        pts = 25.0
        score += pts
        triggered.append(RuleResult(
            "RULE_DEV_UNUSUAL_IP_FLAG", "DEVICE_LOCATION",
            "IP address is associated with VPN, proxy, TOR, or high-risk data center subnet",
            1.0, 1.0, pts
        ).to_dict())

    # 5. Geolocation Velocity Anomaly Flag
    if unusual_loc == 1.0:
        pts = 25.0
        score += pts
        triggered.append(RuleResult(
            "RULE_DEV_UNUSUAL_LOCATION_FLAG", "DEVICE_LOCATION",
            "Impossible travel speed / velocity anomaly detected between successive locations",
            1.0, 1.0, pts
        ).to_dict())

    # 6. Physical Geolocation Disparity Distance
    if geo_disp >= crit_geo:
        pts = 30.0
        score += pts
        triggered.append(RuleResult(
            "RULE_DEV_GEO_DISPARITY_CRITICAL", "DEVICE_LOCATION",
            f"Physical distance disparity between user home and transaction GPS is {geo_disp:.1f} km",
            geo_disp, crit_geo, pts
        ).to_dict())
    elif geo_disp >= high_geo:
        pts = 15.0
        score += pts
        triggered.append(RuleResult(
            "RULE_DEV_GEO_DISPARITY_ELEVATED", "DEVICE_LOCATION",
            f"Physical distance disparity between user home and transaction GPS is {geo_disp:.1f} km",
            geo_disp, high_geo, pts
        ).to_dict())

    # 7. IP Location vs Device GPS Disparity
    if geo_ip_disp >= crit_geo:
        pts = 20.0
        score += pts
        triggered.append(RuleResult(
            "RULE_DEV_IP_GEO_DISPARITY", "DEVICE_LOCATION",
            f"Discrepancy between IP subnet location and device GPS is {geo_ip_disp:.1f} km",
            geo_ip_disp, crit_geo, pts
        ).to_dict())

    # 8. OTP Device Consistency Mismatch
    if otp_device_consist == 0.0:
        pts = 20.0
        score += pts
        triggered.append(RuleResult(
            "RULE_DEV_OTP_INCONSISTENCY", "DEVICE_LOCATION",
            "Device receiving OTP differs from the device initiating the transaction",
            0.0, 1.0, pts
        ).to_dict())

    # 9. Screen Mirroring / Screen Sharing Active
    if screen_mirror == 1.0:
        pts = 30.0
        score += pts
        triggered.append(RuleResult(
            "RULE_DEV_SCREEN_MIRRORING_DETECTED", "DEVICE_LOCATION",
            "Active screen mirroring / remote access software detected during payment flow",
            1.0, 1.0, pts
        ).to_dict())

    return min(100.0, max(0.0, score)), triggered
