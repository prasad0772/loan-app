/* UX helpers: toasts, keyboard shortcuts, modal, form drafts, currency presets */

function showToast(message, tone = "info") {
  let stack = document.getElementById("toast_stack");
  if (!stack) {
    stack = document.createElement("div");
    stack.id = "toast_stack";
    stack.className = "toast-stack";
    document.body.appendChild(stack);
  }
  const el = document.createElement("div");
  el.className = `toast toast-${tone}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    setTimeout(() => el.remove(), 250);
  }, 3600);
}

// Convert server-rendered flashes into subtle toasts
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-flash-msg]").forEach((node) => {
    showToast(node.getAttribute("data-flash-msg"), node.getAttribute("data-flash-tone") || "info");
    node.remove();
  });

  // Currency preset chips
  document.querySelectorAll("[data-preset-target][data-preset-value]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.getAttribute("data-preset-target"));
      if (target) {
        target.value = btn.getAttribute("data-preset-value");
        target.dispatchEvent(new Event("input", { bubbles: true }));
        target.dispatchEvent(new Event("change", { bubbles: true }));
      }
    });
  });

  // LocalStorage draft auto-save for the loan evaluation form
  const form = document.getElementById("loan_form");
  if (form) {
    const DRAFT_KEY = "credilens-loan-draft-v3";
    const draftFields = [
      "loan_amnt", "installment", "purpose", "annual_inc", "monthly_debt",
      "emp_length", "savings", "home_ownership", "collateral", "delinq_2yrs",
      "pub_rec", "revol_util", "total_acc", "has_existing_loan",
      "existing_loan_amount", "existing_loan_remaining", "existing_loan_emi", "existing_loan_tenure",
    ];
    const restoreBtn = document.getElementById("restore_draft_btn");
    const clearBtn = document.getElementById("clear_draft_btn");
    try {
      if (restoreBtn && localStorage.getItem(DRAFT_KEY)) {
        restoreBtn.style.display = "inline-flex";
      }
    } catch (e) {}

    form.addEventListener("input", () => {
      try {
        const snap = {};
        draftFields.forEach((id) => {
          const el = document.getElementById(id);
          if (el) snap[id] = el.value;
        });
        localStorage.setItem(DRAFT_KEY, JSON.stringify(snap));
      } catch (e) {}
    });

    if (restoreBtn) {
      restoreBtn.addEventListener("click", () => {
        try {
          const saved = JSON.parse(localStorage.getItem(DRAFT_KEY) || "{}");
          draftFields.forEach((id) => {
            const el = document.getElementById(id);
            if (el && saved[id] !== undefined) el.value = saved[id];
          });
          if (typeof toggleExistingLoan === "function") toggleExistingLoan();
          if (typeof updateLivePreview === "function") updateLivePreview();
          showToast("Restored your last saved draft.", "success");
        } catch (e) {}
      });
    }
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        try { localStorage.removeItem(DRAFT_KEY); } catch (e) {}
        if (restoreBtn) restoreBtn.style.display = "none";
        showToast("Cleared saved form draft.", "info");
      });
    }
    form.addEventListener("submit", () => {
      try { localStorage.removeItem(DRAFT_KEY); } catch (e) {}
    });
  }

  // Keyboard shortcuts: g+e Evaluate, g+h History, g+m Insights, g+p Portfolio, d Dark mode, ? Help
  let pendingG = false;
  let gTimer = null;
  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
    if (["input", "select", "textarea"].includes(tag) || e.ctrlKey || e.metaKey || e.altKey) return;

    if (e.key === "?") {
      const m = document.getElementById("shortcuts_modal");
      if (m) m.hidden = !m.hidden;
      return;
    }
    if (e.key === "Escape") {
      const m = document.getElementById("shortcuts_modal");
      if (m) m.hidden = true;
      return;
    }
    if (e.key === "d") {
      const t = document.getElementById("theme_toggle");
      if (t) t.click();
      return;
    }
    if (e.key === "/") {
      const q = document.getElementById("q");
      if (q) { e.preventDefault(); q.focus(); }
      return;
    }
    if (e.key === "g") {
      pendingG = true;
      clearTimeout(gTimer);
      gTimer = setTimeout(() => { pendingG = false; }, 1200);
      return;
    }
    if (pendingG) {
      pendingG = false;
      const map = { e: "/", h: "/history", m: "/model-insights", p: "/portfolio", q: "/officer/queue", b: "/batch" };
      if (map[e.key]) window.location.href = map[e.key];
    }
  });
});
