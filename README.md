# Proactive Customer Retention Engine (U.S. Wireless Telecom)

An end-to-end data science and business strategy Proof of Concept (PoC) built on 100,000 U.S. wireless subscriber records. Rather than stopping at churn prediction, this project combines leak-free machine learning (`XGBoost`), per-customer explainability (`TreeSHAP`), Value × Risk segmentation, and timing-corrected 24-month cash-flow modeling to design a profitable, gated retention pilot.

📄 **[View the 15-Slide Executive Proposal (PDF)](report/executive_proposal.pdf)**  
📓 **[Explore the Full Analysis Notebook](notebook/TelecomChurnRetention.ipynb)**

---

## Executive Summary & Key Results

| Metric | Result | Context |
| :--- | :---: | :--- |
| **Test ROC-AUC (`XGBoost`)** | **0.6940** | 95% CI: `0.6868–0.7007` (untouched 20% test set) |
| **Weighted Churn Capture** | **43.5%** | Captured within the top 20% risk tier (`14.9×` D1 vs. D10 risk) |
| **Actionable Playbook Coverage** | **91.7%** | `3,669 / 4,000` high-risk test accounts trigger ≥1 specific CRM playbook |
| **24-Month Cumulative Cash Flow** | **+\$207K** | Base case (`2.0%` churn, `15%` lift, `$50` VIP offer); **Month 17** payback |

---

## 1. Business Problem & Data Audit

In a mature U.S. wireless market (~3.57% CAGR), sustainable profit growth depends on retaining high-value subscribers rather than relying on acquisition. However, blanket retention offers waste margin and can inadvertently trigger churn among low-risk customers.

* **Dataset:** 100,000 subscribers (`Client.csv` + `Record.csv`, 100 merged columns) predicting churn within a **31–60 day** post-observation window.
* **Critical Consulting Catch:** The supplied extract has **49.56% labeled churn** (consistent with a stratified modeling extract). To avoid inflated ROI claims, the model is trained on the balanced extract, then recalibrated via case-control importance weights to an illustrative **2.00%/month** live baseline.
* **Data Hygiene:** Automated anomaly scanning identified `133` physically impossible negative `eqpdays` rows (flagged and imputed), `28` negative billing rows (preserved via `billing_credit_flag`), and `22%–49%` missingness in third-party CRM fields.

### Key Churn Signals from EDA
* **Tenure Cliff:** Sample churn jumps from `28.8%` (Month 9) to `65.1%` (Month 11); Months 11–13 represent `19.7%` of the base but `24.4%` of all churn labels.
* **Handset Aging & Tier:** Aging devices (`33+` months: `60.2%`) and budget handsets (`≤$30`: `57.5%`) churn far more than new or premium (`>$200`: `36.0%`) devices.
* **High-ARPU Exposure:** Subscribers paying `≥$75/mo` make up `22.5%` of the base but `45.3%` of lost monthly revenue.
* **Silent Disengagement:** Zero-care callers (`51.8%`) and steep usage drops (`<-300 MOU`: `55.8%`) signal quiet flight risk; `3+` inactive household lines reach `64.5%`.
* **Regional & Network Friction:** Top-3 highest-churn regions are **Northwest/Rocky Mountain (`56.9%`)**, **South Florida (`53.4%`)**, and **California North (`52.1%`)**.

---

## 2. Machine Learning & Explainability

All models were trained on a leak-free **60% / 20% / 20%** stratified split (`60,000` train / `20,000` validation / `20,000` untouched test) using 113 engineered and cleaned features (excluding protected attribute `ethnic`).

### Validation Benchmark (4 Model Families)

| Model | Val ROC-AUC | Val PR-AUC | Brier Score ↓ | Top-10% Lift | Top-20% Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Champion)** | **0.6923** | **0.6760** | **0.2215** | **1.56×** | 29.07% |
| HistGradientBoosting | 0.6896 | 0.6729 | 0.2223 | 1.54× | **29.18%** |
| Random Forest | 0.6756 | 0.6589 | 0.2273 | 1.50× | 28.44% |
| Logistic Regression | 0.6542 | 0.6307 | 0.2321 | 1.42× | 27.04% |

* **Untouched Test Performance:** `0.6940` ROC-AUC, `0.6809` PR-AUC, `0.2209` Brier score, `1.59×` Top-10% lift, and `73.65%` precision in the top 20%.
* **Responsible-AI Proxy Sensitivity:** Removing 17 socio-demographic proxy features reduces validation ROC-AUC by just `-0.0013` (`0.6909`); also excluding `area` yields `0.6898` (`-0.0025`), confirming a viable behavior-focused alternative.
* **Actionable Reason Codes:** Grouped permutation importance and per-customer `TreeSHAP` values route flagged accounts to targeted CRM playbooks (`Silent Usage 41.1%`, `Tenure Lifecycle 26.3%`, `Plan/Billing 17.3%`, `Handset Aging 10.0%`).

---

## 3. Business Proposal & Quantified Pilot Economics

Subscribers are segmented on a **Value (`≥$60/mo`) × Risk** matrix. The `$60/mo` threshold isolates `33.85%` of the base generating `58.06%` of monthly revenue.

* **Tier 1 Priority Save (`6,787` subs | `$104.93` avg ARPU | `37.29%` 12m churn):** Proactive concierge outreach + plan right-sizing / upgrade paths.
* **Tier 2 Digital Save (`13,211` subs | `$36.71` avg ARPU | `43.38%` 12m churn):** Low-cost automated SMS/app nudges.
* **Low-Risk Base (`50%` of subs):** `$0` retention spend to prevent margin erosion and campaign backfire.

### Financial Impact (Illustrative 100K-Subscriber Base)
* **Fair 4-Arm Equal-Budget Test (`$254.5K`):** `XGBoost` is the only profitable high-value targeting arm (`+$32K` net 12m value, `+12.7%` ROI), outperforming a simple SQL rule (`-$52K`), Random targeting (`-$101K`), and Blanket VIP offers (`-$503K`).
* **24-Month Cash-Flow Timing:** `$388.4K` Year 1 outlay (`$200K` setup + `$188.4K` variable) generates `+$120.0K` 12-month cohort net value (`30.9%` cohort ROI), crosses cash break-even in **Month 17**, and reaches **+\$206.9K** by Month 24 (`11.0%` 24-month break-even lift).
* **Gated 6-Month Rollout:** Weeks 1–4 verify live churn/margins; Weeks 5–18 run a randomized **80/20** controlled pilot in the top-3 highest-churn regions before scaling.

![24-Month Cash-Flow Curve](reports/figures/fig4b_24m_cashflow_curve.png)

---

## 4. Repository Structure

```text
telecom-churn-retention-engine/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md                         # Schema & data placement instructions
├── notebook/
│   └── TelecomChurnRetention.ipynb         # Full reproducible EDA, ML & ROI notebook
└── reports/
    ├── executive_proposal.pdf            # 15-slide executive PoC presentation
    └── figures/                          # High-resolution charts exported from notebook
