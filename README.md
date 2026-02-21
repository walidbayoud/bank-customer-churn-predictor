# Project Retention: Salvaging €1.6M in Annual Bank Revenue via XGBoost Intelligence

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Tuned-FF6600?style=flat-square)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![SMOTE](https://img.shields.io/badge/Class_Balance-SMOTE-4CAF50?style=flat-square)
![Streamlit](https://img.shields.io/badge/Deployed-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Production--Ready-0D9488?style=flat-square)

*A full analytical pipeline that identifies **88% of churning customers** before they leave, enabling a retention program with an **~8× ROI** on campaign spend.*

**[Live Demo →](https://bank-churn-predictor-w.streamlit.app)** &nbsp;·&nbsp; **[Full Notebook →](notebook/notebook.ipynb)** &nbsp;·&nbsp; **[Dataset →](https://www.kaggle.com/datasets/adammaus/predicting-churn-for-bank-customers)**

</div>

---

## Executive Summary

> *A bank losing 20% of its customers annually isn't facing a data problem. It's facing a revenue crisis with a predictive solution.*

With **2,037 customers churning each year** across a 10,000-person European portfolio, this bank is haemorrhaging **€1.63M in annual revenue** to attrition it could see coming. This project builds the early-warning intelligence layer that closes that gap — combining rigorous EDA, best-practice ML, and a quantified business case stress-tested across four scenarios.

### The One Chart — Business Case at a Glance

![Business Case at a Glance](charts/roi_funnel.png)

Every number in this funnel is derived from real model outputs on the dataset. The XGBoost model catches **1,793 of 2,037 annual churners** before they leave. At 50% retention conversion and €50/customer campaign cost, that recovers **€717K** against a **€90K spend** — an **~8× return**. The program is ROI-positive even in the worst-case scenario of 20% conversion.

---

## Where the Problem Lives

The churn problem is **not uniformly distributed**. Three segments are classified as 🔴 Critical risk and account for the majority of strategic exposure:

![Churn Rate by Risk Segment](charts/risk_segments.png)

| Segment | Churn Rate | n | vs. Average | Priority |
|---|---|---|---|---|
| 3–4 Products | 85.9% | 326 | +321% | 🔴 Critical |
| Age 50–60 | 55.7% | 931 | +173% | 🔴 Critical |
| Germany | 32.4% | 2,509 | +59% | 🔴 Critical |
| Inactive Members | 26.9% | 4,849 | +32% | 🟡 Elevated |
| Female Customers | 25.1% | 4,543 | +23% | 🟡 Elevated |
| Portfolio Average | 20.4% | 10,000 | — | — |

---

## The Germany Paradox — 🔴 Critical Risk

Germany is the most strategically important finding in this dataset — and the most difficult to solve with a model alone.

![The Germany Paradox](charts/germany_paradox.png)

**The data rules out every simple explanation:**

- Active German customers still churn at **24.4%** — engagement programs alone don't fix it
- German customers with only 1–2 products still churn at **29.5%** — product complexity isn't the root cause
- Younger German customers (<50) still churn at **29.4%** — it's not demographics

The anomaly **persists across every subgroup**, which is the hallmark of a structural market problem, not a customer profile issue.

**Hypothesis:** High attrition in Germany may be driven by greater consumer sensitivity to penalty fees (e.g., zero-balance maintenance charges), combined with the aggressive zero-fee proposition of local fintech competitors like N26. German banking customers are comparatively price-aware and digitally mobile — making the cost of a suboptimal product significantly higher than in France or Spain.

**Recommended action:** Commission an exit interview study and NPS benchmark against Deutsche Bank, Commerzbank, and N26 before deploying a model-only retention campaign in Germany. The model buys time; structural diagnosis is required to solve the root cause.

---

## Methodology

```
Raw Data (10,000 customers, 13 features)
          │
          ▼
    EDA & Risk Segmentation ──── Business-question-driven analysis of every
          │                       feature; "So-What?" conclusions on each chart
          ▼
    Consultant Deep-Dive ──────── Germany Paradox & Product Overloading
          │                       hypotheses tested and falsified across subgroups
          ▼
    Data Preparation ──────────── Drop identifiers → One-hot encode
          │                       Geography/Gender → MinMax normalise
          ▼
    Baseline Modelling ────────── 6 classifiers, stratified 5-fold CV on
          │                       raw imbalanced data (establishes performance floor)
          ▼
    SMOTE Balancing ───────────── Oversample minority class to 50/50.
          │                       Production pipeline (main.py) applies SMOTE to
          │                       X_train only. Notebook section is illustrative.
          ▼
    XGBoost (Tuned) ───────────── n_estimators=300, lr=0.05, max_depth=5,
          │                       subsample=0.8, colsample_bytree=0.8
          ▼
    Business Evaluation ────────── ROC/PR curves, threshold optimisation
          │                        (0.35 beats 0.5 for high-LTV churn use case),
          │                        4-scenario ROI stress test
          ▼
    Model Governance ──────────── PSI drift monitoring on top 5 features,
          │                       automated retrain triggers, 90-day roadmap
          ▼
    Streamlit Deployment ──────── Real-time churn scoring for new customers
```

### Model Comparison (Post-SMOTE, Stratified 5-Fold CV)

| Model | Accuracy | Churn Recall | AUC-ROC | Selected |
|---|---|---|---|---|
| Logistic Regression | 71.2% | ~55% | ~0.77 | ✗ |
| Naive Bayes | 71.3% | ~60% | ~0.74 | ✗ |
| KNN | 81.9% | ~74% | ~0.87 | ✗ |
| Decision Tree | 82.4% | ~76% | ~0.83 | ✗ |
| Random Forest | 88.8% | ~82% | ~0.94 | ✗ |
| **XGBoost** | **91.0%** | **88%** | **~0.97** | **✓** |

**Why recall over accuracy:** A false negative (missed churner) costs the full customer LTV (~€800/yr). A false positive costs ~€50. Missing a churner is **~16× more expensive** than a false alarm. The recommended decision threshold is **0.35**, not the default 0.5 — this maximises recall while keeping precision acceptable.

---

## Business Case & ROI

### Base Case

| Input | Value |
|---|---|
| Churners identified by model | 1,793 (88% recall) |
| Campaign cost per customer contacted | €50 |
| Retention conversion rate | 50% |
| Customer annual LTV | €800 |
| **Revenue saved** | **€717,200** |
| **Total campaign spend** | **€89,650** |
| **Net benefit** | **€627,550** |
| **ROI multiple** | **~8×** |

### Scenario Stress-Test

| Scenario | Conversion | Cost/Customer | Revenue Saved | ROI | Viable? |
|---|---|---|---|---|---|
| Best Case | 65% | €35 | ~€850K | ~12× | ✅ |
| **Base Case** | **50%** | **€50** | **~€717K** | **~8×** | **✅** |
| Downside | 35% | €65 | ~€500K | ~4× | ✅ |
| **Worst Case** | **20%** | **€80** | **~€285K** | **~2×** | **✅** |

> The program remains ROI-positive even at 20% conversion and €80/customer. Break-even conversion rate is **~12%** — a low bar for any professional retention team.

---

## Strategic Recommendations

### 🟢 Immediate (Days 0–30)
- **Deploy XGBoost in shadow mode** — Score all 10,000 customers weekly. A/B test: 50% of flagged customers receive a retention offer. Validate conversion vs projection. Go/no-go decision at Day 28.
- **Activate inactivity early-warning trigger** — Personalised outreach at 60-day inactivity onset. Inactive members churn at nearly 2× the portfolio rate; disengagement precedes departure by months.

### 🟡 Near-Term (Days 31–60)
- **Full CRM integration** — Automate weekly churn scores to relationship managers. Prioritise Germany segment given 🔴 Critical structural severity.
- **Commission Germany market audit** — Exit interviews + NPS benchmarking vs. N26, Deutsche Bank, Commerzbank.
  - *Hypothesis:* Attrition correlates with sensitivity to zero-balance penalty fees and stronger local fintech alternatives. Quantify price elasticity before deploying retention spend in Germany.

### 🔴 Strategic (Days 61–90)
- **Launch Age 50–60 retirement banking tier** — Dedicated relationship manager, retirement planning services, preferred rates. Target: segment churn from 55.7% → <40% within 12 months.
- **Redesign product bundling UX** — 85.9% churn at 3–4 products signals complexity overload, not cross-sell success. Cap cross-sell at 2 products until onboarding quality improves, or introduce a dedicated multi-product relationship manager.

---

## Model Governance

A production model decays. Without active monitoring, a model that is 91% accurate at launch can silently degrade to 70% within 18 months as customer behaviour shifts with macroeconomic conditions.

### Monitoring Framework

| Signal | 🟢 Stable | 🟡 Watch | 🔴 Action Required |
|---|---|---|---|
| PSI — Age (top predictor) | < 0.10 | 0.10 – 0.25 | > 0.25 → Retrain |
| PSI — Balance | < 0.10 | 0.10 – 0.25 | > 0.25 → Retrain |
| Live churn recall | > 82% | 75 – 82% | < 75% → Immediate retrain |
| Live precision | > 85% | 75 – 85% | < 75% → Review threshold |

**Key drift scenario:** An ECB rate rise that attracts older, wealthier customers while younger customers migrate to fintechs will shift the `Age` feature distribution — the model's strongest predictor. PSI monitoring detects this within 1–2 months, well before accuracy degrades materially.

**Model monitoring:** Automated monthly PSI drift detection on the top 5 features (Age, Balance, NumOfProducts, IsActiveMember, Geography) ensures model performance remains stable as interest rates and market conditions evolve across the EU zone. Retrain triggers fire automatically when PSI exceeds 0.25 on any primary feature or live recall drops below 75%.

**Governance cadence:**
- **Monthly** — Automated PSI report; flag any feature exceeding 0.10
- **Quarterly** — Full model review with business sponsor; re-evaluate decision threshold
- **Annual** — Champion/challenger: retrain from scratch vs. fine-tune existing model

---

## 90-Day Implementation Roadmap

| Phase | Timeline | Key Actions | Success Metric |
|---|---|---|---|
| **A/B Testing** | Days 1–30 | Shadow mode deployment; A/B test 50% of flagged customers; validate conversion; go/no-go at Day 28 | Conversion ≥ 25% |
| **CRM Integration** | Days 31–60 | Full API integration; weekly scoring pipeline; Germany segment prioritised; RM alerts active | 100% score coverage |
| **EU Scaling** | Days 61–90 | Full EU rollout; Age 50–60 product tier launched; first PSI drift report; board ROI presentation | Portfolio churn −15% |

---

## Repository Structure

```
Bank-Customer-Churn-Prediction/
│
├── notebook/
│   └── churn-smart-banking-predicting-customer-attrition.ipynb
│       ├── 1.  Strategic Executive Summary
│       ├── 2.  Data Overview
│       ├── 3.  Exploratory Analysis & Risk Segmentation
│       ├── 4.  Consultant Deep-Dive (Germany Paradox + Product Overloading)
│       ├── 5.  Data Preparation
│       ├── 6.  ML Pipeline — Best-Practice XGBoost + SMOTE
│       ├── 7.  Business Metrics & Cost-Benefit Evaluation
│       ├── 8.  ROI Model + Risk Register + Worst-Case Scenarios
│       ├── 9.  Model Governance & PSI Drift Monitoring
│       ├── 10. 90-Day Implementation Roadmap
│       └── 11. Strategic Conclusions & Recommendations
│
├── charts/
│   ├── roi_funnel.png               ← The business case at a glance
│   ├── risk_segments.png            ← Where the problem is concentrated
│   └── germany_paradox.png          ← Structural market anomaly deep-dive
│
├── code/
│   ├── bank_churn_app.py            ← Streamlit deployment
│   ├── main.py                      ← Training pipeline
│   └── predict.py                   ← Inference module
│
├── data/
│   └── churn_data.csv               ← 10,000 customer records, 13 features
│
├── model/
│   └── model.pickle                 ← Serialised XGBoost model
│
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/Bank-Customer-Churn-Prediction.git
cd Bank-Customer-Churn-Prediction
pip install -r code/requirements.txt

# Run Streamlit app
streamlit run code/bank_churn_app.py

# Run training pipeline
python code/main.py
```

**Core dependencies:** `pandas` · `numpy` · `scikit-learn` · `xgboost` · `imbalanced-learn` · `matplotlib` · `seaborn` · `streamlit`

---

## Technical Stack

| Layer | Technology | Role |
|---|---|---|
| Data manipulation | Pandas, NumPy | Feature engineering, EDA |
| Visualisation | Matplotlib, Seaborn | Risk segmentation, business charts |
| Preprocessing | Scikit-learn | Encoding, normalisation |
| Class balancing | imbalanced-learn (SMOTE) | Minority class oversampling |
| Modelling | XGBoost, Scikit-learn | Classification pipeline |
| Evaluation | Scikit-learn + custom ROI function | AUC, recall, cost-benefit, scenario analysis |
| Deployment | Streamlit | Real-time scoring interface |
| Monitoring | Custom PSI function | Production drift detection |

---

<div align="center">
<sub>Built as a portfolio project demonstrating the intersection of data science and strategic business thinking — the core competency for analytics-driven consulting.</sub>
</div>
