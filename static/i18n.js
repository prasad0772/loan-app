/* Lightweight English / Hindi UI translation dictionary (zero CDN deps) */

const I18N_DICT = {
  en: {
    nav_evaluate: "Evaluate",
    nav_insights: "Model Insights",
    nav_history: "History",
    nav_queue: "Review Queue",
    nav_batch: "Batch CSV",
    nav_portfolio: "Portfolio",
    nav_customers: "Customers",
    nav_password: "Change Password",
    nav_users: "Users",
    nav_logout: "Sign Out",
    hero_title: "In-Principle Loan Approval & Explainable Risk Engine",
    pan_title: "Quick Customer Lookup (Optional Synthetic PAN)",
    doc_title: "Auto-Fill from Salary Slip / Bank Statement PDF",
    form_title: "Loan Application Details",
    history_title: "Underwriting Decision Audit Log",
    insights_title: "Model Evaluation, Real Benchmark, Fairness & Drift",
    portfolio_title: "Executive Portfolio Analytics",
    queue_title: "Credit Officer Manual Review Queue",
    batch_title: "Batch CSV Underwriting",
    cust_title: "Customer Profile Directory",
    pw_title: "Change Password",
    shap_title: "Explainable AI — Exact Per-Applicant TreeSHAP Breakdown",
    sec_loan: "1. Requested Loan Terms",
    sec_income: "2. Income, Obligations & Stability",
    sec_credit: "3. Credit Profile",
    sec_existing: "4. Existing Active Loan Details",
    lbl_loan_amnt: "Requested Loan Amount (₹)",
    lbl_installment: "Proposed Monthly EMI (₹)",
    lbl_purpose: "Loan Purpose",
    lbl_annual_inc: "Annual Gross Income (₹)",
    lbl_monthly_debt: "Other Monthly Obligations (₹)",
    lbl_emp_length: "Employment Experience (Years)",
    lbl_savings: "Liquid Savings / Bank Balance (₹)",
    lbl_home: "Home Ownership",
    lbl_collateral: "Collateral Available?",
    lbl_delinq: "Delinquencies (Last 2 Yrs)",
    lbl_pub_rec: "Public Derogatory Records",
    lbl_revol: "Credit Utilization (%)",
    lbl_total_acc: "Total Credit Accounts",
    btn_submit: "Run Risk Assessment & Generate XAI Report",
    btn_fetch_pan: "Fetch Customer Profile",
    btn_pdf: "Download PDF Letter",
    btn_print: "Print View",
  },
  hi: {
    nav_evaluate: "मूल्यांकन",
    nav_insights: "मॉडल विवरण",
    nav_history: "इतिहास",
    nav_queue: "समीक्षा कतार",
    nav_batch: "बैच CSV",
    nav_portfolio: "पोर्टफोलियो",
    nav_customers: "ग्राहक",
    nav_password: "पासवर्ड बदलें",
    nav_users: "उपयोगकर्ता",
    nav_logout: "लॉग आउट",
    hero_title: "सैद्धांतिक ऋण स्वीकृति एवं व्याख्यात्मक जोखिम प्रणाली",
    pan_title: "त्वरित ग्राहक खोज (वैकल्पिक PAN)",
    doc_title: "सैलरी स्लिप / बैंक स्टेटमेंट PDF से ऑटो-फ़िल",
    form_title: "ऋण आवेदन विवरण",
    history_title: "निर्णय ऑडिट लॉग एवं इतिहास",
    insights_title: "मॉडल मूल्यांकन, बेंचमार्क, निष्पक्षता और ड्रिफ्ट",
    portfolio_title: "पोर्टफोलियो विश्लेषण डैशबोर्ड",
    queue_title: "क्रेडिट अधिकारी समीक्षा कतार",
    batch_title: "बैच CSV अंडरराइटिंग",
    cust_title: "ग्राहक प्रोफ़ाइल निर्देशिका",
    pw_title: "पासवर्ड बदलें",
    shap_title: "व्याख्यात्मक AI — सटीक TreeSHAP विवरण",
    sec_loan: "1. अनुरोधित ऋण शर्तें",
    sec_income: "2. आय, देनदारियाँ और स्थिरता",
    sec_credit: "3. क्रेडिट प्रोफ़ाइल",
    sec_existing: "4. मौजूदा सक्रिय ऋण विवरण",
    lbl_loan_amnt: "अनुरोधित ऋण राशि (₹)",
    lbl_installment: "प्रस्तावित मासिक EMI (₹)",
    lbl_purpose: "ऋण का उद्देश्य",
    lbl_annual_inc: "वार्षिक सकल आय (₹)",
    lbl_monthly_debt: "अन्य मासिक देनदारियाँ (₹)",
    lbl_emp_length: "कार्य अनुभव (वर्ष)",
    lbl_savings: "तरल बचत / बैंक बैलेंस (₹)",
    lbl_home: "आवास स्थिति",
    lbl_collateral: "क्या गारंटी (कोलैटरल) उपलब्ध है?",
    lbl_delinq: "पिछली चूक (पिछले 2 वर्ष)",
    lbl_pub_rec: "सार्वजनिक प्रतिकूल रिकॉर्ड",
    lbl_revol: "क्रेडिट उपयोग (%)",
    lbl_total_acc: "कुल क्रेडिट खाते",
    btn_submit: "जोखिम मूल्यांकन चलाएँ और XAI रिपोर्ट बनाएँ",
    btn_fetch_pan: "ग्राहक प्रोफ़ाइल लाएँ",
    btn_pdf: "PDF पत्र डाउनलोड करें",
    btn_print: "प्रिंट करें",
  },
};

function applyLanguage(lang) {
  const safe = lang === "hi" ? "hi" : "en";
  const dict = I18N_DICT[safe];
  document.documentElement.setAttribute("data-lang", safe);
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) el.textContent = dict[key];
  });
  const btn = document.getElementById("lang_toggle");
  if (btn) btn.textContent = safe === "hi" ? "EN" : "हिं";
  try { localStorage.setItem("credilens-lang", safe); } catch (e) {}
}

document.addEventListener("DOMContentLoaded", () => {
  let lang = "en";
  try { lang = localStorage.getItem("credilens-lang") || "en"; } catch (e) {}
  applyLanguage(lang);
  const btn = document.getElementById("lang_toggle");
  if (btn) {
    btn.addEventListener("click", () => {
      const next = (document.documentElement.getAttribute("data-lang") === "hi") ? "en" : "hi";
      applyLanguage(next);
      if (typeof showToast === "function") {
        showToast(next === "hi" ? "भाषा: हिन्दी सक्रिय" : "Language switched to English", "info");
      }
    });
  }
});
