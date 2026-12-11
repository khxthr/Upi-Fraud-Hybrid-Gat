/**
 * UPI Fraud Shield — Interactive Fintech Client Logic
 * Synchronized with 43-Feature Frozen Hybrid GAT Deployment Bundle
 */

document.addEventListener('DOMContentLoaded', () => {
  // Navigation elements
  const navTabs = document.querySelectorAll('.nav-tab');
  const viewSections = document.querySelectorAll('.view-section');
  const btnGoToAnalyze = document.getElementById('btnGoToAnalyze');
  const historyCounter = document.getElementById('historyCounter');

  // Scenario containers
  const dashboardScenarioGrid = document.getElementById('dashboardScenarioGrid');
  const analyzeScenarioPills = document.getElementById('analyzeScenarioPills');

  // Form & Inputs
  const form = document.getElementById('transactionForm');
  const submitBtn = document.getElementById('submitBtn');
  const submitBtnText = document.getElementById('submitBtnText');
  const resetBtn = document.getElementById('resetBtn');

  // Results elements
  const decisionPillLarge = document.getElementById('decisionPillLarge');
  const fraudProbDisplay = document.getElementById('fraudProbDisplay');
  const latencyPill = document.getElementById('latencyPill');
  const gaugeNeedle = document.getElementById('gaugeNeedle');
  const gaugeScoreNum = document.getElementById('gaugeScoreNum');

  // Notices & Context
  const coldStartBox = document.getElementById('coldStartBox');
  const coldStartMsg = document.getElementById('coldStartMsg');
  const componentList = document.getElementById('componentList');
  const graphStateBadge = document.getElementById('graphStateBadge');
  const valUserDeg = document.getElementById('valUserDeg');
  const valMerchDeg = document.getElementById('valMerchDeg');
  const valDeviceUsers = document.getElementById('valDeviceUsers');
  const valBurst = document.getElementById('valBurst');
  const graphNotesList = document.getElementById('graphNotesList');

  // Explanations
  const explanationSummary = document.getElementById('explanationSummary');
  const triggeredRulesBox = document.getElementById('triggeredRulesBox');
  const rulesList = document.getElementById('rulesList');
  const factorsList = document.getElementById('factorsList');

  // History Elements
  const historyTable = document.getElementById('historyTable');
  const historyTableBody = document.getElementById('historyTableBody');
  const historyEmptyState = document.getElementById('historyEmptyState');
  const historySearch = document.getElementById('historySearch');
  const filterDecision = document.getElementById('filterDecision');
  const btnClearHistory = document.getElementById('btnClearHistory');

  // KPI Dashboard Elements
  const kpiTotalTxns = document.getElementById('kpiTotalTxns');
  const kpiFraudBlocked = document.getElementById('kpiFraudBlocked');
  const kpiLegitAllowed = document.getElementById('kpiLegitAllowed');
  const kpiLatency = document.getElementById('kpiLatency');

  // Application State
  let activeScenarios = [];
  let evaluationHistory = [];
  let selectedScenarioIdx = -1;

  // ==========================================================================
  // 1. Navigation / Tab Switching
  // ==========================================================================
  function switchTab(targetTabId) {
    navTabs.forEach(tab => {
      const isTarget = tab.dataset.tab === targetTabId;
      tab.classList.toggle('active', isTarget);
      tab.setAttribute('aria-selected', isTarget ? 'true' : 'false');
    });

    viewSections.forEach(sec => {
      const match = sec.id.toLowerCase() === `view${targetTabId}`;
      sec.classList.toggle('active', match);
    });

    // If switching to history, re-render
    if (targetTabId === 'history') {
      renderHistoryTable();
    }
  }

  navTabs.forEach(tab => {
    tab.addEventListener('click', () => switchTab(tab.dataset.tab));
  });

  if (btnGoToAnalyze) {
    btnGoToAnalyze.addEventListener('click', () => switchTab('analyze'));
  }

  // ==========================================================================
  // 2. Load Scenarios from Server
  // ==========================================================================
  async function loadScenarios() {
    try {
      const res = await fetch('/api/scenarios');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      activeScenarios = data.scenarios || [];

      renderDashboardScenarios(activeScenarios);
      renderAnalyzeScenarioPills(activeScenarios);

      // Check URL parameters for preset and tab routing
      const urlParams = new URLSearchParams(window.location.search);
      const tabParam = urlParams.get('tab');
      const scParam = urlParams.get('scenario');
      let targetIdx = 0;
      let shouldSubmit = false;

      if (scParam !== null) {
        shouldSubmit = true;
        const parsed = parseInt(scParam, 10);
        if (!isNaN(parsed) && parsed >= 0 && parsed < activeScenarios.length) {
          targetIdx = parsed;
        } else {
          const found = activeScenarios.findIndex(s => s.id === scParam);
          if (found !== -1) targetIdx = found;
        }
      }

      if (tabParam) {
        switchTab(tabParam);
      }

      if (activeScenarios.length > 0) {
        selectScenario(activeScenarios[targetIdx], targetIdx, shouldSubmit);
      }
    } catch (err) {
      console.error('Failed to load scenarios:', err);
      if (dashboardScenarioGrid) {
        dashboardScenarioGrid.innerHTML = `<p style="color: #DC2626; font-size: 13px;">Failed to load presets: ${err.message}</p>`;
      }
    }
  }

  // Render scenario cards on the Dashboard view
  function renderDashboardScenarios(scenarios) {
    if (!dashboardScenarioGrid) return;
    dashboardScenarioGrid.innerHTML = '';

    scenarios.forEach((sc, idx) => {
      const card = document.createElement('div');
      card.className = 'scenario-card-btn';
      card.dataset.idx = idx;

      let badgeClass = 'badge-allow';
      if (sc.expected_decision === 'MFA_REQUIRED') badgeClass = 'badge-mfa';
      if (sc.expected_decision === 'BLOCK_OR_FLAG') badgeClass = 'badge-block';

      card.innerHTML = `
        <div class="sc-header">
          <span class="sc-title">${escapeHtml(sc.name)}</span>
          <span class="badge ${badgeClass}">${sc.expected_decision}</span>
        </div>
        <p class="sc-desc">${escapeHtml(sc.description)}</p>
        <div class="sc-meta">Click to Run Analysis &rarr;</div>
      `;

      card.addEventListener('click', () => {
        selectScenario(sc, idx, true);
        switchTab('analyze');
      });

      dashboardScenarioGrid.appendChild(card);
    });
  }

  // Render scenario pills on the Analyze view
  function renderAnalyzeScenarioPills(scenarios) {
    if (!analyzeScenarioPills) return;
    analyzeScenarioPills.innerHTML = '';

    scenarios.forEach((sc, idx) => {
      const pill = document.createElement('button');
      pill.type = 'button';
      pill.className = `pill-btn ${idx === selectedScenarioIdx ? 'active' : ''}`;
      pill.id = `analyzePill-${idx}`;
      pill.dataset.idx = idx;

      let badgeClass = 'badge-allow';
      if (sc.expected_decision === 'MFA_REQUIRED') badgeClass = 'badge-mfa';
      if (sc.expected_decision === 'BLOCK_OR_FLAG') badgeClass = 'badge-block';

      pill.innerHTML = `
        <span>${escapeHtml(sc.name)}</span>
        <span class="badge-micro ${badgeClass}">${sc.expected_decision}</span>
      `;

      pill.addEventListener('click', () => {
        selectScenario(sc, idx, true);
      });

      analyzeScenarioPills.appendChild(pill);
    });
  }

  // Populate form from scenario data
  function selectScenario(sc, idx, triggerSubmit = true) {
    selectedScenarioIdx = idx;

    // Update active pill state
    document.querySelectorAll('.pill-btn').forEach((b, i) => {
      b.classList.toggle('active', i === idx);
    });

    const payload = sc.payload || {};
    document.getElementById('txnAmount').value = payload.amount !== undefined ? payload.amount : 450.0;
    document.getElementById('txnType').value = payload.transaction_type || 'P2M';
    document.getElementById('userId').value = payload.user_id || 'owilliams';
    document.getElementById('merchantId').value = payload.merchant_id || 'da2aec1a-42d5-4b13-bbe7-3a5ce249005b';
    document.getElementById('deviceId').value = payload.device_id || '3bc5984c-bcea-42fb-a66f-0a32e62fd5a1';
    document.getElementById('location').value = payload.location || 'Mumbai, IN';

    document.getElementById('unseenMerchantToggle').checked = !!payload.is_unseen_merchant;
    document.getElementById('velocity1h').value = payload.user_txn_velocity_1h !== undefined ? payload.user_txn_velocity_1h : 1;
    document.getElementById('velocity24h').value = payload.user_txn_velocity_24h !== undefined ? payload.user_txn_velocity_24h : 2;
    document.getElementById('timeSinceLast').value = payload.time_since_last_user_txn_sec !== undefined ? payload.time_since_last_user_txn_sec : 3600;

    document.getElementById('rapidTxnFlag').checked = !!payload.rapid_transaction_flag;
    document.getElementById('oddHoursFlag').checked = !!payload.odd_hours_flag;
    document.getElementById('deviceSwitchFlag').checked = !!payload.device_switch_flag;
    document.getElementById('simSwapFlag').checked = !!payload.sim_swap_flag;
    document.getElementById('vpnProxyFlag').checked = !!payload.vpn_proxy_flag;
    document.getElementById('highRiskMccFlag').checked = !!payload.high_risk_mcc_flag;

    if (triggerSubmit) {
      submitTransaction(payload);
    }
  }

  // ==========================================================================
  // 3. Form Submission & API Detection
  // ==========================================================================
  form.addEventListener('submit', (e) => {
    e.preventDefault();

    // Clear active pill selection when manually submitting customized values
    document.querySelectorAll('.pill-btn').forEach(b => b.classList.remove('active'));

    const formData = {
      amount: parseFloat(document.getElementById('txnAmount').value) || 0,
      transaction_type: document.getElementById('txnType').value,
      user_id: document.getElementById('userId').value.trim(),
      merchant_id: document.getElementById('merchantId').value.trim(),
      device_id: document.getElementById('deviceId').value.trim(),
      location: document.getElementById('location').value.trim(),
      is_unseen_merchant: document.getElementById('unseenMerchantToggle').checked,
      user_txn_velocity_1h: parseInt(document.getElementById('velocity1h').value, 10) || 0,
      user_txn_velocity_24h: parseInt(document.getElementById('velocity24h').value, 10) || 0,
      time_since_last_user_txn_sec: parseFloat(document.getElementById('timeSinceLast').value) || 0,
      rapid_transaction_flag: document.getElementById('rapidTxnFlag').checked ? 1.0 : 0.0,
      odd_hours_flag: document.getElementById('oddHoursFlag').checked ? 1.0 : 0.0,
      device_switch_flag: document.getElementById('deviceSwitchFlag').checked ? 1.0 : 0.0,
      sim_swap_flag: document.getElementById('simSwapFlag').checked ? 1.0 : 0.0,
      vpn_proxy_flag: document.getElementById('vpnProxyFlag').checked ? 1.0 : 0.0,
      high_risk_mcc_flag: document.getElementById('highRiskMccFlag').checked ? 1.0 : 0.0,
    };

    submitTransaction(formData);
  });

  resetBtn.addEventListener('click', () => {
    if (activeScenarios.length > 0) {
      selectScenario(activeScenarios[0], 0, true);
    } else {
      form.reset();
    }
  });

  async function submitTransaction(payload) {
    setLoadingState(true);
    document.body.dataset.evalState = 'evaluating';

    try {
      const res = await fetch('/api/detect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      const data = await res.json();
      if (!res.ok || data.status !== 'success') {
        throw new Error(data.message || `Server returned HTTP ${res.status}`);
      }

      renderResults(data);
      recordHistory(payload, data);
      updateKpis();
      document.body.dataset.evalState = 'completed';
    } catch (err) {
      console.error('Detection failed:', err);
      document.body.dataset.evalState = 'error';
      if (explanationSummary) {
        explanationSummary.innerHTML = `<span style="color: var(--red); font-weight: 600;">Evaluation Error:</span> ${escapeHtml(err.message)}`;
      }
    } finally {
      setLoadingState(false);
    }
  }

  function setLoadingState(loading) {
    if (loading) {
      submitBtn.disabled = true;
      submitBtnText.textContent = 'Evaluating GAT...';
      latencyPill.textContent = 'Calculating...';
    } else {
      submitBtn.disabled = false;
      submitBtnText.textContent = 'Analyze Transaction';
    }
  }

  // ==========================================================================
  // 4. Render Evaluation Results
  // ==========================================================================
  function renderResults(data) {
    const pred = data.prediction || {};
    const display = data.display || {};
    const score = pred.final_risk_score !== undefined ? pred.final_risk_score : 0;
    const prob = pred.fraud_probability !== undefined ? pred.fraud_probability : 0;
    const decision = pred.decision || 'ALLOW';
    const serverMs = data.server_processing_time_ms || 0;
    const modelMs = pred.detection_latency_ms || 0;

    // Latency with clear distinction between model time, e2e time, and project target
    latencyPill.textContent = `Model: ${modelMs.toFixed(1)}ms | E2E API: ${serverMs.toFixed(1)}ms (Project Target: <50ms)`;

    // Decision Badge
    decisionPillLarge.textContent = decision;
    decisionPillLarge.className = 'decision-badge-large';
    if (decision === 'ALLOW') decisionPillLarge.classList.add('allow');
    else if (decision === 'MFA_REQUIRED') decisionPillLarge.classList.add('mfa');
    else decisionPillLarge.classList.add('block');

    // Calibrated Probability & Score
    fraudProbDisplay.textContent = `${(prob * 100).toFixed(2)}%`;
    gaugeScoreNum.textContent = score.toFixed(2);

    // Semi-Circular Gauge Needle Angle (-90deg to +90deg)
    const angle = -90 + (Math.max(0, Math.min(100, score)) / 100) * 180;
    gaugeNeedle.style.transform = `rotate(${angle}deg)`;

    // Cold-Start Alert Box
    const graphContext = display.graph_context || {};
    if (graphContext.is_cold_start) {
      coldStartBox.style.display = 'flex';
      coldStartMsg.textContent = graphContext.cold_start_notice ||
        'Unseen merchant entity. Zero-vector dynamic fallback embedding applied with validation-fitted Platt calibration.';
      graphStateBadge.textContent = 'Cold Start Fallback';
      graphStateBadge.className = 'badge-subtle text-amber';
    } else {
      coldStartBox.style.display = 'none';
      graphStateBadge.textContent = 'Graph Connected';
      graphStateBadge.className = 'badge-subtle';
    }

    // Synchronized Component Breakdown
    renderComponentBreakdown(display.component_breakdown || {});

    // Graph Context Metrics
    valUserDeg.textContent = graphContext.user_graph_degree !== undefined ? graphContext.user_graph_degree : 0;
    valMerchDeg.textContent = graphContext.merchant_graph_degree !== undefined ? graphContext.merchant_graph_degree : 0;
    valDeviceUsers.textContent = graphContext.shared_device_users !== undefined ? graphContext.shared_device_users : 0;
    valBurst.textContent = graphContext.user_burst_30m !== undefined ? graphContext.user_burst_30m : 0;

    graphNotesList.innerHTML = '';
    const notes = graphContext.evidence_items || [];
    if (notes.length === 0) {
      graphNotesList.innerHTML = '<li>Standard counterparty topology.</li>';
    } else {
      notes.forEach(note => {
        const li = document.createElement('li');
        li.textContent = note;
        graphNotesList.appendChild(li);
      });
    }

    // Decision Explanation Narrative
    const explanation = display.explanation || {};
    explanationSummary.textContent = explanation.summary || pred.summary || 'Transaction evaluated.';

    // Policy Rules
    const rules = explanation.triggered_rules || [];
    if (rules.length > 0) {
      triggeredRulesBox.style.display = 'block';
      rulesList.innerHTML = rules.map(r => `
        <li class="rule-pill">
          <span>⚠️</span>
          <span><strong>[${escapeHtml(r.severity || 'ALERT')}]</strong> ${escapeHtml(r.description || r.rule)}</span>
        </li>
      `).join('');
    } else {
      triggeredRulesBox.style.display = 'none';
      rulesList.innerHTML = '';
    }

    // Top Factors
    factorsList.innerHTML = '';
    const factors = explanation.top_factors || [];
    if (factors.length === 0) {
      factorsList.innerHTML = '<div class="factor-card"><span class="factor-name">All metrics within baseline thresholds</span></div>';
    } else {
      factors.forEach(f => {
        const card = document.createElement('div');
        card.className = 'factor-card';

        let scoreColor = 'var(--green)';
        if (f.score >= 70) scoreColor = 'var(--red)';
        else if (f.score >= 40) scoreColor = 'var(--amber)';

        card.innerHTML = `
          <span class="factor-name">${escapeHtml(f.description || f.factor)}</span>
          <span class="factor-score" style="color: ${scoreColor};">Score: ${f.score.toFixed(1)}</span>
        `;
        factorsList.appendChild(card);
      });
    }
  }

  // Render synchronized 5-factor component breakdown
  function renderComponentBreakdown(breakdown) {
    componentList.innerHTML = '';
    const keys = Object.keys(breakdown);

    if (keys.length === 0) {
      componentList.innerHTML = '<p class="text-muted" style="font-size: 12px;">No component data available.</p>';
      return;
    }

    keys.forEach(k => {
      const item = breakdown[k];
      const row = document.createElement('div');
      row.className = 'component-item';

      let barColor = 'var(--green)';
      if (item.score >= 70) {
        barColor = 'var(--red)';
      } else if (item.score >= 40) {
        barColor = 'var(--amber)';
      }

      // Calculate weighted score contribution to composite score
      const weightNum = parseFloat(item.weight_pct) || 0;
      const contrib = (item.score * (weightNum / 100)).toFixed(2);

      row.innerHTML = `
        <div class="comp-meta-row">
          <span class="comp-name">${escapeHtml(item.name)} <span class="comp-weight">(${item.weight_pct})</span></span>
          <span class="comp-score-contrib">Score: ${item.score.toFixed(1)} &rarr; +${contrib} pts</span>
        </div>
        <div class="comp-track">
          <div class="comp-bar" style="width: ${Math.min(100, Math.max(0, item.score))}%; background-color: ${barColor};"></div>
        </div>
      `;
      componentList.appendChild(row);
    });
  }

  // Helper to normalize transaction history objects
  function normalizeRecord(item) {
    if (!item) return null;
    const scoreVal = Number(item.score !== undefined ? item.score : (item.risk_score !== undefined ? item.risk_score : 0));
    const probVal = Number(item.prob !== undefined ? item.prob : (item.fraud_probability !== undefined ? item.fraud_probability : 0));
    const amtVal = Number(item.amount !== undefined ? item.amount : 0);
    const latVal = Number(item.latency_ms !== undefined ? item.latency_ms : (item.detection_latency_ms !== undefined ? item.detection_latency_ms : 0));

    return {
      txn_id: String(item.txn_id || item.transaction_id || `txn_${Date.now().toString(36)}`),
      timestamp: String(item.timestamp || new Date().toLocaleTimeString()),
      amount: isNaN(amtVal) ? 0.0 : amtVal,
      type: String(item.type || item.transaction_type || 'P2M'),
      sender: String(item.sender || item.user_id || 'unknown'),
      recipient: String(item.recipient || item.merchant_id || 'unknown'),
      score: isNaN(scoreVal) ? 0.0 : scoreVal,
      prob: isNaN(probVal) ? 0.0 : probVal,
      decision: String(item.decision || 'ALLOW'),
      risk_level: String(item.risk_level || 'LOW'),
      latency_ms: isNaN(latVal) ? 0.0 : latVal,
      payload: item.payload || {},
    };
  }

  // ==========================================================================
  // 5. Transaction History & Audit Log
  // ==========================================================================
  function recordHistory(payload, data) {
    const pred = data.prediction || {};
    const norm = normalizeRecord({
      txn_id: pred.transaction_id || `txn_${Date.now().toString(36)}`,
      timestamp: new Date().toLocaleTimeString(),
      amount: payload.amount,
      type: payload.transaction_type,
      sender: payload.user_id,
      recipient: payload.merchant_id,
      score: pred.final_risk_score,
      prob: pred.fraud_probability,
      decision: pred.decision,
      risk_level: pred.risk_level,
      latency_ms: pred.detection_latency_ms,
      payload: payload,
    });

    if (norm) {
      const existingIdx = evaluationHistory.findIndex(h => h.txn_id === norm.txn_id);
      if (existingIdx !== -1) {
        evaluationHistory[existingIdx] = norm;
      } else {
        evaluationHistory.unshift(norm);
      }
      if (evaluationHistory.length > 100) evaluationHistory.pop();
    }

    if (historyCounter) historyCounter.textContent = evaluationHistory.length;
    renderHistoryTable();
  }

  async function fetchServerHistory() {
    try {
      const res = await fetch('/api/history');
      if (res.ok) {
        const data = await res.json();
        const serverHistory = data.history || [];
        serverHistory.forEach(rawItem => {
          const norm = normalizeRecord(rawItem);
          if (norm && !evaluationHistory.some(h => h.txn_id === norm.txn_id)) {
            evaluationHistory.push(norm);
          }
        });
        if (historyCounter) historyCounter.textContent = evaluationHistory.length;
        renderHistoryTable();
        updateKpis();
      }
    } catch (e) {
      console.warn('Could not fetch server history:', e);
    }
  }

  function renderHistoryTable() {
    if (!historyTableBody) return;
    const filterTerm = (historySearch ? historySearch.value : '').toLowerCase().trim();
    const filterDec = filterDecision ? filterDecision.value : 'ALL';

    const filtered = evaluationHistory.filter(item => {
      const matchesSearch = !filterTerm ||
        (item.txn_id && item.txn_id.toLowerCase().includes(filterTerm)) ||
        (item.sender && item.sender.toLowerCase().includes(filterTerm)) ||
        (item.recipient && item.recipient.toLowerCase().includes(filterTerm));

      const matchesDecision = filterDec === 'ALL' || item.decision === filterDec;

      return matchesSearch && matchesDecision;
    });

    if (filtered.length === 0) {
      historyTable.style.display = 'none';
      historyEmptyState.style.display = 'flex';
      return;
    }

    historyTable.style.display = 'table';
    historyEmptyState.style.display = 'none';
    historyTableBody.innerHTML = '';

    filtered.forEach(item => {
      const tr = document.createElement('tr');

      let badgeClass = 'badge-allow';
      if (item.decision === 'MFA_REQUIRED') badgeClass = 'badge-mfa';
      if (item.decision === 'BLOCK_OR_FLAG') badgeClass = 'badge-block';

      tr.innerHTML = `
        <td class="font-mono text-muted" style="font-size: 11.5px;">${escapeHtml(item.txn_id)}</td>
        <td style="font-size: 12px;">${escapeHtml(item.timestamp)}</td>
        <td><strong>₹${Number(item.amount).toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</strong></td>
        <td><span class="badge" style="background:#F1F5F9; color:#475569; border:1px solid #CBD5E1;">${escapeHtml(item.type)}</span></td>
        <td style="font-size: 12px;">
          <div><span class="text-muted">From:</span> <strong>${escapeHtml(item.sender)}</strong></div>
          <div><span class="text-muted">To:</span> <span class="font-mono" style="font-size: 11px;">${escapeHtml(item.recipient.slice(0, 16))}...</span></div>
        </td>
        <td><strong>${(item.score ?? 0).toFixed(2)}</strong></td>
        <td>${((item.prob ?? 0) * 100).toFixed(2)}%</td>
        <td><span class="badge ${badgeClass}">${item.decision}</span></td>
        <td>
          <button type="button" class="btn btn-secondary btn-reanalyze" style="height: 30px; padding: 0 10px; font-size: 11.5px;">
            Re-Analyze
          </button>
        </td>
      `;

      const reanalyzeBtn = tr.querySelector('.btn-reanalyze');
      reanalyzeBtn.addEventListener('click', () => {
        if (item.payload && Object.keys(item.payload).length > 0) {
          selectScenario({ name: 'Custom Re-Analyze', payload: item.payload }, -1, true);
          switchTab('analyze');
        }
      });

      historyTableBody.appendChild(tr);
    });
  }

  if (historySearch) {
    historySearch.addEventListener('input', renderHistoryTable);
  }
  if (filterDecision) {
    filterDecision.addEventListener('change', renderHistoryTable);
  }

  if (btnClearHistory) {
    btnClearHistory.addEventListener('click', () => {
      evaluationHistory = [];
      if (historyCounter) historyCounter.textContent = '0';
      renderHistoryTable();
      updateKpis();
    });
  }

  // ==========================================================================
  // 6. Update KPI Counters
  // ==========================================================================
  function updateKpis() {
    const baseTotal = 26393;
    const baseBlocked = 4545;
    const baseAllowed = 21848;

    if (kpiTotalTxns) kpiTotalTxns.textContent = baseTotal.toLocaleString();
    if (kpiFraudBlocked) kpiFraudBlocked.textContent = baseBlocked.toLocaleString();
    if (kpiLegitAllowed) kpiLegitAllowed.textContent = baseAllowed.toLocaleString();
  }

  // Helper function to sanitize text against XSS
  function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  // ==========================================================================
  // 7. Initialize Application
  // ==========================================================================
  async function initApp() {
    document.body.dataset.evalState = 'ready';
    await fetchServerHistory();
    await loadScenarios();
  }

  initApp();
});
