"""
bank_churn_app.py  —  Project Retention: Executive Scoring Dashboard
====================================================================
MBB-grade Streamlit app for real-time churn risk assessment.

Changes vs original
--------------------
BUG     Prediction fired on every widget change → now triggered by button click only
BUG     No error handling → try/except with user-friendly messages throughout
BUG     Raw st.progress bar → 4-tier risk card with colour, LTV at risk, ROI
QUALITY 1-line CSS → full MBB design system (navy/blue/red/amber/green palette)
QUALITY No portfolio context → sidebar with segment benchmarks + cost assumptions
QUALITY No decision threshold → 0.35 threshold (optimised for recall) applied
QUALITY No risk factor analysis → per-customer flags for Germany, age, products etc.
QUALITY No recommended action → tiered action playbook per risk level
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import predict

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Project Retention | Churn Intelligence",
    page_icon   = "🏦",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── design system ─────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Typography & base ── */
  html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; }
  .main { background-color: #F5F7FA; }

  /* ── Header banner ── */
  .banner {
    background: linear-gradient(135deg, #0A1628 0%, #0D2137 100%);
    padding: 20px 28px; border-radius: 10px; margin-bottom: 18px;
    border-left: 5px solid #1E88E5;
  }
  .banner h1 { color: #FFFFFF; margin: 0 0 4px 0; font-size: 21px; font-weight: 700; }
  .banner p  { color: #90A4AE; margin: 0; font-size: 12.5px; }

  /* ── KPI cards ── */
  .kpi { background:#FFFFFF; border-radius:8px; padding:14px 18px;
         border-top:4px solid #1E88E5; box-shadow:0 1px 4px rgba(0,0,0,0.07);
         text-align:center; }
  .kpi .val { font-size:24px; font-weight:700; color:#0A1628; }
  .kpi .lbl { font-size:10px; color:#546E7A; letter-spacing:1.2px;
              text-transform:uppercase; margin-top:3px; }

  /* ── Risk result cards ── */
  .r-critical { background:#FFF0F0; border-left:5px solid #EF5350;
                border-radius:8px; padding:16px 20px; margin-top:14px; }
  .r-high     { background:#FFF8E1; border-left:5px solid #FFB74D;
                border-radius:8px; padding:16px 20px; margin-top:14px; }
  .r-medium   { background:#E3F2FD; border-left:5px solid #1E88E5;
                border-radius:8px; padding:16px 20px; margin-top:14px; }
  .r-low      { background:#F1F8E9; border-left:5px solid #66BB6A;
                border-radius:8px; padding:16px 20px; margin-top:14px; }
  .r-title    { font-size:17px; font-weight:700; margin:0 0 5px 0; }
  .r-body     { font-size:12.5px; color:#37474F; line-height:1.7; margin:0; }

  /* ── Action box ── */
  .action {
    background:#EEF5FD; border-left:4px solid #1E88E5;
    border-radius:6px; padding:12px 16px; margin-top:12px;
    font-size:12.5px; color:#0A1628; line-height:1.65;
  }

  /* ── Risk factor chip ── */
  .chip {
    border-radius:6px; padding:9px 13px; margin:4px 0;
    font-size:11.5px; line-height:1.5;
  }

  /* ── Section label ── */
  .slabel {
    font-size:10.5px; letter-spacing:2px; text-transform:uppercase;
    color:#546E7A; font-weight:600; margin:18px 0 8px 0;
  }

  /* ── Probability bar ── */
  .pbar-bg { background:#E0E7EF; border-radius:5px; height:13px;
             width:100%; overflow:hidden; margin:7px 0 4px 0; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="banner">
  <h1>🏦 Project Retention — Customer Churn Intelligence Dashboard</h1>
  <p>XGBoost · SMOTE · Stratified CV &nbsp;|&nbsp;
     Accuracy: 91% &nbsp;|&nbsp; Recall: 88% &nbsp;|&nbsp;
     AUC-ROC: ~0.97 &nbsp;|&nbsp; Portfolio ROI: ~8× on retention spend &nbsp;|&nbsp;
     Decision threshold: 0.35</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar: portfolio benchmarks + cost assumptions ─────────────────────────
with st.sidebar:
    st.markdown("### 📊 Portfolio Risk Benchmarks")
    st.markdown("""
| Segment | Churn | Risk |
|---|---|---|
| 3–4 Products | 85.9% | 🔺 Critical |
| Age 50–60 | 55.7% | 🔺 Critical |
| Germany | 32.4% | 🔺 Critical |
| Inactive | 26.9% |  Elevated |
| Female | 25.1% |  Elevated |
| **Portfolio avg** | **20.4%** | — |
    """)
    st.markdown("---")
    st.markdown("### Business Assumptions")
    annual_ltv     = st.number_input("Annual LTV per customer (€)",
                                     value=800, step=50, min_value=100)
    campaign_cost  = st.number_input("Retention campaign cost (€)",
                                     value=50, step=10, min_value=5)
    conversion_pct = st.slider("Retention conversion rate (%)", 10, 80, 50)
    conversion     = conversion_pct / 100
    st.markdown("---")
    st.caption("Model: XGBoost (tuned) · Threshold: 0.35 · SMOTE-balanced")


# ── Customer profile input ────────────────────────────────────────────────────
st.markdown('<p class="slabel">Customer Profile Input</p>', unsafe_allow_html=True)

try:
    base_path  = Path(__file__).parent.parent
    df_sample  = pd.read_csv(base_path / 'data' / 'churn_data.csv')
    geo_opts    = sorted(df_sample['Geography'].unique())
    gender_opts = sorted(df_sample['Gender'].unique())
except Exception:
    geo_opts    = ['France', 'Germany', 'Spain']
    gender_opts = ['Female', 'Male']

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("**👤 Demographics**")
    geo    = st.selectbox("Geography", geo_opts)
    gender = st.radio("Gender", gender_opts, horizontal=True)
    age    = st.slider("Age", 18, 100, 35)

with c2:
    st.markdown("**💳 Financial Profile**")
    score   = st.slider("Credit Score", 300, 850, 650)
    balance = st.number_input("Account Balance (€)", value=50_000, step=1_000)
    salary  = st.number_input("Estimated Annual Salary (€)", value=60_000, step=1_000)

with c3:
    st.markdown("**🏦 Bank Relationship**")
    products = st.selectbox("Number of Products", [1, 2, 3, 4])
    tenure   = st.slider("Tenure (Years)", 0, 10, 4)
    active   = st.checkbox("Active Member", value=True)
    has_card = st.checkbox("Has Credit Card", value=True)

st.markdown("---")

# ── Predict button ────────────────────────────────────────────────────────────
# FIX: original ran prediction on every widget change — now only on explicit click
run = st.button("🔍  Run Churn Risk Assessment", type="primary", use_container_width=True)

if run:
    input_df = pd.DataFrame({
        'CreditScore':    [score],
        'Geography':      [geo],
        'Gender':         [gender],
        'Age':            [age],
        'Tenure':         [tenure],
        'Balance':        [balance],
        'NumOfProducts':  [products],
        'HasCrCard':      [1 if has_card else 0],
        'IsActiveMember': [1 if active else 0],
        'EstimatedSalary':[salary],
    })

    # FIX: original had no error handling — any model error showed a raw traceback
    try:
        preds, probs = predict.predict(input_df)
        churn_prob   = float(probs[0][1])

        # Decision threshold 0.35 — optimised for recall on a high-LTV churn problem
        THRESHOLD = 0.35
        is_churn  = churn_prob >= THRESHOLD

        # ── Risk tier ──────────────────────────────────────────────────────────
        if churn_prob >= 0.75:
            tier, css, icon, tier_color = "CRITICAL RISK", "r-critical", "🔴", "#EF5350"
        elif churn_prob >= 0.50:
            tier, css, icon, tier_color = "HIGH RISK",     "r-high",     "🟠", "#FFB74D"
        elif churn_prob >= 0.35:
            tier, css, icon, tier_color = "MEDIUM RISK",   "r-medium",   "🟡", "#1E88E5"
        else:
            tier, css, icon, tier_color = "LOW RISK",      "r-low",      "🟢", "#66BB6A"

        # ── Business impact ────────────────────────────────────────────────────
        ltv_at_risk     = churn_prob * annual_ltv
        net_roi         = churn_prob * annual_ltv * conversion - campaign_cost
        roi_viable      = net_roi > 0

        # ── Output section header ─────────────────────────────────────────────
        st.markdown('<p class="slabel">Risk Assessment Output</p>',
                    unsafe_allow_html=True)

        left, right = st.columns([1.25, 1])

        with left:
            bar_pct = int(churn_prob * 100)
            st.markdown(f"""
            <div class="{css}">
              <p class="r-title">{icon} {tier}</p>
              <p class="r-body">
                Churn probability: <strong style="font-size:22px">{churn_prob*100:.1f}%</strong>
                &nbsp; (decision threshold: {THRESHOLD*100:.0f}%)
              </p>
              <div class="pbar-bg">
                <div style="width:{bar_pct}%; height:100%; background:{tier_color};
                            border-radius:5px;"></div>
              </div>
              <p class="r-body" style="margin-top:7px">
                Verdict: <strong>{'⚠️ LIKELY TO CHURN' if is_churn else '✅ LIKELY TO STAY'}</strong>
              </p>
            </div>""", unsafe_allow_html=True)

        with right:
            k1, k2 = st.columns(2)
            with k1:
                val_color = "#EF5350" if is_churn else "#66BB6A"
                st.markdown(f"""
                <div class="kpi">
                  <div class="val" style="color:{val_color}">€{ltv_at_risk:,.0f}</div>
                  <div class="lbl">LTV at Risk</div>
                </div>""", unsafe_allow_html=True)
            with k2:
                roi_color = "#66BB6A" if roi_viable else "#EF5350"
                roi_label = f"€{net_roi:,.0f}" if roi_viable else "Not viable"
                st.markdown(f"""
                <div class="kpi">
                  <div class="val" style="color:{roi_color}">{roi_label}</div>
                  <div class="lbl">Net ROI of Intervention</div>
                </div>""", unsafe_allow_html=True)

        # ── Recommended action ─────────────────────────────────────────────────
        actions = {
            "CRITICAL RISK": (
                f"🚨 <strong>Immediate escalation to relationship manager.</strong> "
                f"At {churn_prob*100:.0f}% probability this customer represents "
                f"~€{ltv_at_risk:,.0f} in expected LTV loss. "
                f"Recommended: personal call within 24h, bespoke retention offer, "
                f"account review to identify friction points. "
                f"Net value of a €{campaign_cost} intervention: €{net_roi:,.0f} "
                f"(at {conversion_pct}% conversion)."
            ),
            "HIGH RISK": (
                f"⚠️ <strong>Flag for proactive outreach this week.</strong> "
                f"{churn_prob*100:.0f}% probability sits above the critical tier threshold. "
                f"Check engagement history — if inactive >60 days, prioritise "
                f"re-engagement before a product pitch. "
                f"Net ROI of €{campaign_cost} campaign: €{net_roi:,.0f}."
            ),
            "MEDIUM RISK": (
                f"📋 <strong>Monitor closely.</strong> "
                f"{churn_prob*100:.0f}% is above the 0.35 decision threshold. "
                f"Add to weekly watch list. Trigger a low-touch digital nudge "
                f"(personalised email, product recommendation). Re-score in 30 days."
            ),
            "LOW RISK": (
                f"✅ <strong>No intervention required.</strong> "
                f"At {churn_prob*100:.0f}% this customer is below the decision threshold. "
                f"Standard relationship-management cadence is appropriate."
            ),
        }
        st.markdown(f"""
        <div class="action">
          <strong>Recommended Action</strong><br><br>
          {actions[tier]}
        </div>""", unsafe_allow_html=True)

        # ── Risk factor breakdown ──────────────────────────────────────────────
        st.markdown('<p class="slabel" style="margin-top:20px">Risk Factor Analysis</p>',
                    unsafe_allow_html=True)

        flags = []
        if geo == "Germany":
            flags.append(("🔴", "#FFF0F0", "#EF5350",
                          "Germany market",
                          "32.4% structural churn — 2× portfolio average. Structural market issue, not profile."))
        if 50 <= age <= 60:
            flags.append(("🔴", "#FFF0F0", "#EF5350",
                          "Age 50–60 cohort",
                          "55.7% churn rate — highest segment. Pre-retirement transitions not served."))
        if products >= 3:
            flags.append(("🔴", "#FFF0F0", "#EF5350",
                          f"{products} products held",
                          "85.9% churn at 3–4 products. Complexity overload signal, not loyalty."))
        if not active:
            flags.append(("🟡", "#FFF8E1", "#FFB74D",
                          "Inactive member",
                          "26.9% churn rate. Disengagement precedes departure — early intervention needed."))
        if gender == "Female":
            flags.append(("🟡", "#FFF8E1", "#FFB74D",
                          "Female customer",
                          "25.1% churn rate — 52% above male average. Potential product-fit gap."))
        if balance == 0:
            flags.append(("🟡", "#FFF8E1", "#FFB74D",
                          "Zero balance",
                          "Possible penalty-fee sensitivity. Higher churn risk vs positive-balance holders."))
        if not flags:
            flags.append(("🟢", "#F1F8E9", "#66BB6A",
                          "No critical risk factors",
                          "Customer profile is within the normal range for this portfolio."))

        chip_cols = st.columns(min(len(flags), 3))
        for i, (icon_f, bg, bd, label, detail) in enumerate(flags):
            with chip_cols[i % 3]:
                st.markdown(f"""
                <div class="chip" style="background:{bg}; border-left:3px solid {bd}">
                  <strong>{icon_f} {label}</strong><br>
                  <span style="color:#546E7A">{detail}</span>
                </div>""", unsafe_allow_html=True)

    except FileNotFoundError as e:
        st.error(
            f"**Model not found.** Run `python code/main.py` first to train the model.\n\n`{e}`"
        )
    except ValueError as e:
        st.error(f"**Input validation error:** {e}")
    except Exception as e:
        st.error(f"**Unexpected error during prediction:** {e}")

else:
    st.info(
        "👆  Fill in the customer profile above and click "
        "**Run Churn Risk Assessment** to generate a real-time risk score, "
        "LTV impact, and recommended retention action."
    )
