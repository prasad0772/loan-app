/* Live debounced ML What-If re-scoring via POST /api/predict (save_history: false) */

function initLiveWhatIf(baseApp, safeCap, monthlyInc, existingOblig) {
  const sliders = ["sim_amount", "sim_emi", "sim_savings", "sim_util", "sim_collateral"];
  const els = Object.fromEntries(sliders.map((id) => [id, document.getElementById(id)]));
  if (!els.sim_amount || !els.sim_emi) return;

  let timer = null;
  let controller = null;

  function renderShapMini(contribs) {
    const host = document.getElementById("sim_shap_live");
    if (!host || !Array.isArray(contribs)) return;
    host.innerHTML = "";
    contribs.slice(0, 6).forEach((item) => {
      const row = document.createElement("div");
      row.className = "shap-row";
      row.style.fontSize = "12px";
      const cls = item.direction === "increases_risk" ? "up" : "down";
      const sign = item.shap_value >= 0 ? "+" : "";
      row.innerHTML =
        `<div><span class="shap-feat-name"></span></div>` +
        `<div class="shap-track" style="height:14px;"><div class="shap-center"></div>` +
        `<div class="shap-bar ${cls}" style="width:${(item.bar_pct / 2).toFixed(1)}%;"></div></div>` +
        `<div class="shap-num ${cls}">${sign}${Number(item.shap_value).toFixed(3)}</div>`;
      row.querySelector(".shap-feat-name").textContent = `${item.label} (${item.display_value})`;
      host.appendChild(row);
    });
  }

  function runLiveScore() {
    const amt = parseFloat(els.sim_amount.value);
    const emi = parseFloat(els.sim_emi.value);
    const sav = els.sim_savings ? parseFloat(els.sim_savings.value) : Number(baseApp.savings);
    const util = els.sim_util ? parseFloat(els.sim_util.value) : Number(baseApp.revol_util);
    const col = els.sim_collateral ? (els.sim_collateral.checked ? 1 : 0) : Number(baseApp.collateral);

    document.getElementById("sim_amount_lbl").textContent = formatINR(amt);
    document.getElementById("sim_emi_lbl").textContent = formatINR(emi);
    if (els.sim_savings) document.getElementById("sim_savings_lbl").textContent = formatINR(sav);
    if (els.sim_util) document.getElementById("sim_util_lbl").textContent = `${util.toFixed(0)}%`;

    const foir = monthlyInc > 0 ? ((existingOblig + emi) / monthlyInc) * 100 : 999;
    const foirEl = document.getElementById("sim_foir");
    if (foirEl) {
      foirEl.textContent = `${foir.toFixed(1)}%`;
      foirEl.className = "kpi-value sm " + (foir > 60 ? "rejected" : (foir > 50 ? "review" : "approved"));
    }

    const statusEl = document.getElementById("sim_live_status");
    if (statusEl) statusEl.textContent = "Re-scoring ML model…";

    if (controller) controller.abort();
    controller = new AbortController();

    const payload = {
      ...baseApp,
      loan_amnt: amt,
      installment: emi,
      savings: sav,
      revol_util: util,
      collateral: col,
      save_history: false,
      include_recourse: false,
    };

    const csrfMeta = document.querySelector('meta[name="csrf-token"]');
    fetch("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": csrfMeta ? csrfMeta.getAttribute("content") : "",
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    })
      .then((r) => r.json().then((d) => ({ ok: r.ok, d })))
      .then(({ ok, d }) => {
        if (!ok) {
          if (statusEl) statusEl.textContent = d.error || "Invalid scenario";
          return;
        }
        const res = d.decision;
        const decEl = document.getElementById("sim_decision");
        if (decEl) {
          decEl.textContent = res.decision;
          decEl.className = `kpi-value sm ${res.decision_tone}`;
        }
        const pdEl = document.getElementById("sim_pd");
        if (pdEl) pdEl.textContent = `${res.risk_pct.toFixed(2)}% (${res.pd_low_pct.toFixed(1)}–${res.pd_high_pct.toFixed(1)}%)`;
        const aprEl = document.getElementById("sim_apr");
        if (aprEl) aprEl.textContent = `${res.offered_apr_pct.toFixed(2)}%`;
        const elEl = document.getElementById("sim_el");
        if (elEl) elEl.textContent = formatINR(res.expected_loss);

        if (statusEl) statusEl.textContent = "Live ML synced ✓";
        renderShapMini(d.explainability.top_contributions);
      })
      .catch((err) => {
        if (err.name !== "AbortError" && statusEl) {
          statusEl.textContent = "Offline / unavailable";
        }
      });
  }

  sliders.forEach((id) => {
    const el = els[id];
    if (!el) return;
    el.addEventListener(id === "sim_collateral" ? "change" : "input", () => {
      clearTimeout(timer);
      timer = setTimeout(runLiveScore, 280);
    });
  });

  // Expose quick apply hook for Counterfactual Recourse buttons
  window.applyRecourseToSimulator = (ov) => {
    if (ov.loan_amnt !== undefined) els.sim_amount.value = Math.min(Number(els.sim_amount.max), Math.max(Number(els.sim_amount.min), Number(ov.loan_amnt)));
    if (ov.installment !== undefined) els.sim_emi.value = Math.min(Number(els.sim_emi.max), Math.max(Number(els.sim_emi.min), Number(ov.installment)));
    if (els.sim_savings && ov.savings !== undefined) els.sim_savings.value = Math.min(Number(els.sim_savings.max), Math.max(Number(els.sim_savings.min), Number(ov.savings)));
    if (els.sim_util && ov.revol_util !== undefined) els.sim_util.value = Number(ov.revol_util);
    if (els.sim_collateral && ov.collateral !== undefined) els.sim_collateral.checked = Number(ov.collateral) === 1;
    runLiveScore();
    els.sim_amount.scrollIntoView({ behavior: "smooth", block: "center" });
    if (typeof showToast === "function") showToast("Loaded recourse scenario into Live What-If.", "success");
  };
}
