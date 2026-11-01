# 🧠 RealWorld-DS-ML

> A structured, domain-by-domain Data Science and Machine Learning portfolio built on **realistic, production-style data** — not clean Kaggle datasets.

---

## 👤 About This Repository

This repository is my personal **hands-on learning and mastery system** for Data Science and Machine Learning.

Every project here simulates how data actually exists in real companies — messy, incomplete, inconsistent, and full of edge cases. The goal is not just to train models, but to build the intuition and decision-making ability of a real DS/ML engineer working in production environments.

> **Anyone can run a model on clean data. The real skill is knowing what to do when the data is broken — and being able to explain every decision you made.**

---

## 🎯 Purpose & Goals

- Build **deep hands-on expertise** in classical ML — preprocessing, EDA, feature engineering, model selection, and evaluation
- Simulate **real production data environments** — the kind of messy, multi-table, inconsistent data you encounter at companies like Swiggy, Ola, Flipkart, and HDFC Bank
- Develop strong **storytelling and reasoning skills** — not just what the model outputs, but *why* certain decisions were made at every step
- Cover **multiple business domains** to understand how DS/ML problems differ by industry
- Build a **credible, well-documented portfolio** that demonstrates practical expertise to recruiters and engineering teams

---

## 🗂️ Repository Structure

```
realworld-ds-ml/
│
├── ride_sharing/                    ← Domain 1 (Complete — 5 Projects)
│   ├── surge_pricing/               ✅ Regression
│   ├── cancellation_prediction/     ✅ Multi-class Classification
│   ├── eta_prediction/              ✅ Regression with Baseline
│   ├── fraud_detection/             ✅ Hierarchical Binary + Multi-class
│   └── driver_churn/                ✅ Binary Classification + Time Series
│
├── finance/                         ← Domain 2 (In Progress — 3 of 4 Complete)
│   ├── personal_finance_clv/        ✅ Regression + PySpark + SQLite
│   ├── loan_default_risk/           ✅ Binary Classification + Basel III EL
│   └── insurance_claim_prediction/  ✅ Tweedie Regression + FastAPI
│
├── healthcare/                      ← Domain 3 (Coming Soon)
│
└── README.md
```

---

## 🏗️ How Each Project Is Built

Every project follows the same rigorous, production-style workflow:

**Step 1 — Data Generation:** Raw data generated using Python to simulate messy, multi-table production data including intentional nulls, duplicates, outliers, and inconsistencies.

**Step 2 — Data Cleaning:** Every cleaning decision is documented and justified — why rows were dropped vs imputed, which strategy was chosen, how outliers were handled.

**Step 3 — EDA:** Deep visual and statistical exploration to extract business insights before touching a model.

**Step 4 — Feature Engineering:** Domain-specific feature creation, encoding strategies, scaling decisions, and feature selection.

**Step 5 — Model Training:** Multiple models trained and compared with proper cross-validation.

**Step 6 — Evaluation:** Every model evaluated across multiple metrics with written justification and business recommendations.

---

## ✅ Completed Projects

---

### Domain 1 — Ride Sharing (Bangalore, 2025)

All five projects share the same city (Bangalore), 25 zones with real GPS coordinates, same public holidays, and same monsoon weather patterns — a coherent domain story across five different ML problem types.

---

### 1. 🚗 Surge Pricing Prediction
**`ride_sharing/surge_pricing/`**

**Type:** Regression | **Target:** `surge_multiplier` (1.0–4.5)

| Metric | Value |
|---|---|
| Best Model | XGBoost |
| Test RMSE | 0.1049 |
| Test R² | 0.9332 |
| CV RMSE | 0.1051 ± 0.0007 |

**Key Concepts:** Cyclical encoding · Target encoding · IQR capping · SHAP · Segment error analysis

**Top Finding:** `fare_per_km` (engineered) was the strongest predictor. Non-linear hour patterns make tree models outperform linear models significantly.

---

### 2. 🚫 Ride Cancellation Prediction
**`ride_sharing/cancellation_prediction/`**

**Type:** Multi-class Classification | **Target:** `ride_outcome` (0/1/2)
**Distribution:** 77.7% completed / 15.8% driver cancel / 6.5% user cancel

| Metric | Value |
|---|---|
| Best Model | Random Forest + SMOTE |
| CV Macro F1 | 0.6353 ± 0.0025 |

**Key Concepts:** Structural nulls · Leakage prevention · SMOTE vs class weights · Macro F1 · **CV revealing true winner** (all models tied at 0.39 on single split)

---

### 3. ⏱️ Driver ETA Prediction
**`ride_sharing/eta_prediction/`**

**Type:** Regression with Real-World Baseline

| Metric | App Baseline | XGBoost | Improvement |
|---|---|---|---|
| MAE | 2.09 min | **1.30 min** | ✅ 37.7% |
| RMSE | 3.36 min | **1.96 min** | ✅ 41.7% |
| MAPE | 12.58% | 21.86% | ❌ Worse |

**Key Concepts:** Haversine distance · Log transformation · Multicollinearity · Physics features · **MAPE paradox**

**Top Finding:** `traffic_distance_interaction` correlation 0.895. Severe traffic causes 9x longer ETA — completely non-linear.

---

### 4. 🔍 Ride Transaction Fraud Detection
**`ride_sharing/fraud_detection/`**

**Type:** Hierarchical Binary + Multi-class | **Imbalance:** 32:1

| Metric | Value |
|---|---|
| Stage 1 AP (LightGBM) | **0.8795** |
| Recall at threshold | 81.1% |
| False alarm rate | 0.32% |
| Investigation efficiency | **30x vs random** |

**Key Concepts:** Extreme imbalance · Average Precision · F-beta (β=2) · Isolation Forest · One-Class SVM · GPS spoofing detection · **Perfect scores = investigate** (Stage 2 artifact documented)

---

### 5. 📉 Driver Churn Prediction
**`ride_sharing/driver_churn/`**

**Type:** Binary Classification + Time Series
**Data:** 80,000 weekly rows → 5,000 driver-level features

| Metric | Simulated | Realistic Estimate |
|---|---|---|
| ROC-AUC | 1.0000* | 0.75-0.88 |
| Retention ROI | — | **13.6x** |

*Perfect scores diagnosed as definitional circularity — documented.

**Key Concepts:** Weekly time-series data · Panel-to-cross-section · Temporal leakage prevention · Trend features (linear slope) · Window comparison · RFM framework · **Second perfect score investigation**

**Top Finding:** Rising cancellation rate (cancel_slope) is the single strongest churn signal. 3-4 week pre-churn behavioral decline is the actionable intervention window.

---

### Domain 2 — Finance (In Progress)

---

### 6. 🏦 Indian Banking CLV Prediction
**`finance/personal_finance_clv/`**

**Type:** Regression | **Target:** `clv_next_12months` (₹)
**Scale:** 33+ million rows | **Engine:** PySpark 4.2.0 + SQLite

| Metric | Value |
|---|---|
| Best Model | Random Forest |
| Test RMSE | ₹57,519 |
| Test R² | **0.7582** |
| CV R² | 0.7470 ± 0.0082 |
| Baseline RMSE | ₹116,978 |
| RMSE Improvement | **50.8% over baseline** |

**CLV Distribution:** 8.5% of customers (very_high) generate 63.8% of portfolio CLV

**Key Concepts:** SQLite JDBC → PySpark · SparkSQL CTEs · Window functions on 16M rows · Log-space regression (log1p/expm1) · Product pivot (long→wide) · Rolling 3-month spend · Segment-level evaluation · RM assignment ROI

**Top Finding (SHAP):** `total_portfolio_value` dominates at 1.6284 SHAP — 23x higher than `monthly_income` (0.0705). What customers HAVE predicts CLV better than what they EARN.

**HNI R²=0.074** — most valuable segment (63.8% of CLV) performs worst. Documented honestly with roadmap to fix.

**Business Value:** Model-based RM assignment achieves 94.9% precision vs 83.9% income-based — 110 fewer wasted assignments per 1,000 customers.

---

### 7. 🏦 Loan Default Risk Scoring
**`finance/loan_default_risk/`**

**Type:** Binary Classification | **Target:** `is_defaulted` (0/1) + `expected_loss` (₹)
**Scale:** 813,692 repayment rows | **Engine:** PySpark 4.2.0 + SQLite
**Default Definition:** 90+ Days Past Due (RBI NPA standard)

| Metric | Value |
|---|---|
| Overall default rate | 7.02% (13:1 imbalance) |
| Total Portfolio EL | ₹18.64 crore |
| EL ratio | 0.49% of portfolio value |
| Best KS Statistic | 99.7%* |

*Inflated due to architectural temporal leakage — diagnosed and documented.

**Application Funnel:** 55.7% approved / 37.7% rejected / 6.6% pending

**Default by Loan Type:** business 12.0% → home loan 4.2%

**Key Concepts:** Expected Loss (PD × LGD × EAD) · Basel III · KS Statistic · Calibration diagrams · Vintage analysis · DPD trajectory features · SMA classification · FOIR · Reject inference · **Third perfect score investigation (architectural temporal leakage)**

**Top Finding:** max_dpd IS the NPA criterion — definitional identity, not leakage. After removing 8 temporally leaking features, still 0.9994+ AUC due to architectural issue (full repayment history conflates feature and label windows). Realistic estimate: AUC 0.78-0.88.

**DPD Trajectory:** Non-defaulters flat at 2.15 DPD across all windows. Defaulters: 7.11 → 19.10 → 27.01. DPD acceleration +24.88/window is the early warning signal.

---

### 8. 🚗 Motor Insurance Claim Cost Prediction
**`finance/insurance_claim_prediction/`**

**Type:** Tweedie Regression | **Target:** `claim_amount` (₹, zero-inflated)
**Scale:** 97,978 policies | **Engine:** PySpark + SQLite + FastAPI

| Metric | Value |
|---|---|
| Claim rate | 36.5% (63.5% zero claims) |
| Tweedie power p | 1.67 (compound Poisson-Gamma) |
| GLM Norm Gini | **0.7443** |
| LightGBM Norm Gini | 0.7428 |
| Premium baseline | 0.6913 |
| Gain over premium | **+0.051 Gini points** |

**Key Concepts:** Zero-inflated distribution · Tweedie regression · Frequency × Severity decomposition · Two-part model · Normalised Gini · NCB (No Claim Bonus) · IDV (Insured Declared Value) · Loss ratio · GLM rating relativities (IRDAI) · Gain attribution · Adverse selection · Label corruption audit · FastAPI serving layer

**Top Finding (Gain Attribution):** 54% of the gain over the premium comes from correcting a policy-type pricing mistake, not from novel ML discovery. The remaining 46% (+0.023 Gini) represents genuine feature signal confirmed on artifact-free rows.

**GLM Top Relativity:** log_idv x2.254 — IDV is the dominant driver. A BMW costs 188x more to insure than a Bajaj two-wheeler in absolute terms.

**Adverse Selection:** If the 20% most overcharged customers leave (TP-only: currently charged 2.66x actual cost), portfolio loss ratio rises from 106% to 119%.

**Production API:**
- FastAPI with `/health`, `/quote`, `/quote/batch`, `/explain`
- 200/200 parity tests (zero training-serving skew)
- 37/37 route tests
- Dockerfile included
- Gender excluded from served model

---

## 📈 Skills & Concepts Coverage Matrix

### Core ML Problem Types

| Concept | Surge | Cancel | ETA | Fraud | Churn | CLV | Loan | Insurance |
|---|---|---|---|---|---|---|---|---|
| Regression | ✅ | — | ✅ | — | — | ✅ | — | ✅ |
| Binary Classification | — | — | — | ✅ | ✅ | — | ✅ | — |
| Multi-class Classification | — | ✅ | — | ✅ | — | — | — | — |
| Hierarchical Pipeline | — | — | — | ✅ | — | — | — | — |
| Anomaly Detection | — | — | — | ✅ | — | — | — | — |
| Time Series Data | — | — | — | — | ✅ | — | — | — |
| Big Data (PySpark) | — | — | — | — | — | ✅ | ✅ | ✅ |
| Zero-inflated Target | — | — | — | — | — | — | — | ✅ |
| Tweedie Regression | — | — | — | — | — | — | — | ✅ |

### Data Engineering

| Concept | Surge | Cancel | ETA | Fraud | Churn | CLV | Loan | Insurance |
|---|---|---|---|---|---|---|---|---|
| Multi-table joins | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Structural nulls | — | ✅ | — | — | — | — | ✅ | ✅ |
| Null as evidence | — | — | — | ✅ | — | — | ✅ | — |
| Physics-based validation | — | — | ✅ | ✅ | — | — | — | — |
| Panel-to-cross-section | — | — | — | — | ✅ | ✅ | ✅ | ✅ |
| SQLite + JDBC | — | — | — | — | — | ✅ | ✅ | ✅ |
| PySpark distributed | — | — | — | — | — | ✅ | ✅ | ✅ |
| Label integrity audit | — | — | — | — | — | — | — | ✅ |

### Feature Engineering

| Concept | Surge | Cancel | ETA | Fraud | Churn | CLV | Loan | Insurance |
|---|---|---|---|---|---|---|---|---|
| Cyclical encoding | ✅ | ✅ | ✅ | ✅ | — | — | — | — |
| Target encoding | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — | — |
| Physics-based features | — | — | ✅ | ✅ | — | — | — | — |
| Log transformation | — | — | ✅ | — | — | ✅ | — | ✅ |
| Trend / slope features | — | — | — | — | ✅ | — | — | — |
| Rolling window (PySpark) | — | — | — | — | — | ✅ | — | — |
| DPD trajectory | — | — | — | — | — | — | ✅ | — |
| SMA classification | — | — | — | — | — | — | ✅ | — |
| FOIR / DTI ratios | — | — | — | — | — | — | ✅ | — |
| Frequency × Severity | — | — | — | — | — | — | — | ✅ |
| IDV / NCB features | — | — | — | — | — | — | — | ✅ |
| Quote-time leakage map | — | — | — | — | — | — | — | ✅ |

### Evaluation & Business Framing

| Concept | Surge | Cancel | ETA | Fraud | Churn | CLV | Loan | Insurance |
|---|---|---|---|---|---|---|---|---|
| SHAP analysis | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — | ✅ |
| Beat real-world baseline | — | — | ✅ | — | — | — | — | ✅ |
| Segment-level analysis | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Business cost framing | — | — | — | ✅ | ✅ | ✅ | ✅ | ✅ |
| Perfect scores = investigate | — | — | — | ✅ | ✅ | — | ✅ | — |
| Expected Loss (Basel III) | — | — | — | — | — | — | ✅ | — |
| KS Statistic | — | — | — | — | — | — | ✅ | — |
| Normalised Gini | — | — | — | — | — | — | — | ✅ |
| GLM relativities | — | — | — | — | — | — | — | ✅ |
| Gain attribution | — | — | — | — | — | — | — | ✅ |
| Adverse selection | — | — | — | — | — | — | — | ✅ |
| Regulatory framing (RBI/IRDAI) | — | — | — | — | — | — | ✅ | ✅ |

### Production and Deployment

| Concept | Projects |
|---|---|
| FastAPI REST API | Insurance |
| Parity test (training-serving skew) | Insurance |
| Pydantic input validation | Insurance |
| SHAP explanations in API response | Insurance |
| Route tests (pytest + httpx) | Insurance |
| Docker containerisation | Insurance |

---

## 🔢 Portfolio Statistics

| Stat | Value |
|---|---|
| Total projects | 8 |
| Total notebooks | 51 |
| Total rows of data generated | ~34 million |
| ML problem types covered | 7 (regression, binary, multi-class, anomaly, time series, Tweedie, hierarchical) |
| Total models trained | 70+ |
| Domains completed | 1 of 2 planned (finance in progress) |
| Largest dataset | 33M rows (CLV transactions) |
| Big data engine | PySpark 4.2.0 + SQLite JDBC |
| Perfect score investigations | 3 (all documented honestly) |
| Production APIs built | 1 (insurance, FastAPI) |
| Parity tests | 200/200 passed |
| Route tests | 37/37 passed |

---

## 🔁 The Perfect Score Pattern — Three Investigations

Every portfolio has limitations. This one documents them explicitly.

| Project | Score | Root Cause | Type |
|---|---|---|---|
| Fraud Detection Stage 2 | Macro F1 = 1.0000 | Composite features encoded generator labels | Feature encoding |
| Driver Churn | ROC-AUC = 1.0000 | rides_ratio measured same event as churn label | Temporal adjacency |
| Loan Default | AUC = 0.9994+ | Repayment history conflates feature and label windows | Architectural temporal |

All three were caught immediately, root cause identified, realistic performance estimated from industry benchmarks, and documented in the project README. This self-critical analysis demonstrates more data science maturity than any perfect score could.

---

## 🗺️ Roadmap

### Domain 2 — Finance (Continuing)
**Completed:**
- ✅ Personal Finance CLV Prediction
- ✅ Loan Default Risk Scoring
- ✅ Motor Insurance Claim Prediction

**Planned:**
- 🔜 Stock Portfolio Risk Analysis (VaR, market regimes)

### Domain 3 — Healthcare (Next Domain)
**Planned Projects:**
- Patient Readmission Prediction
- Disease Risk Scoring
- Treatment Outcome Prediction

**New Concepts Planned:**
- Missing not at random (MNAR)
- Calibration curves for medical probability outputs
- Cost-sensitive learning for high-stakes outcomes
- Survival analysis concepts

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Core DS/ML | Python, Pandas, NumPy, Scikit-learn |
| Big Data | PySpark 4.2.0, SQLite, JDBC |
| Gradient Boosting | XGBoost, LightGBM |
| Visualization | Matplotlib, Seaborn |
| Explainability | SHAP |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Statistical Models | TweedieRegressor, LogisticRegression |
| API | FastAPI, Uvicorn, Pydantic v2 |
| Testing | pytest, httpx |
| Containerisation | Docker |
| Data Generation | Faker, custom simulation logic |
| Environment | Anaconda, Jupyter Notebooks, VS Code |

---

## 🚀 How to Run Any Project

```bash
# Clone the repo
git clone https://github.com/[username]/realworld-ds-ml.git
cd realworld-ds-ml

# Set up environment
python -m venv venv
venv\Scripts\activate           # Windows
source venv/bin/activate        # Mac/Linux

# Install core dependencies
pip install pandas numpy matplotlib seaborn scikit-learn
pip install xgboost lightgbm shap imbalanced-learn faker pyspark

# Ride sharing projects
cd ride_sharing/surge_pricing
python src/data_generator.py
jupyter notebook

# Finance CLV (requires PySpark + SQLite JAR)
cd finance/personal_finance_clv
$env:CLV_DB_PATH = "D:\your\path\finance_clv.db"
python src/data_generator.py
jupyter notebook

# Loan Default Risk
cd finance/loan_default_risk
python src/data_generator.py
jupyter notebook

# Insurance Claim (notebooks + API)
cd finance/insurance_claim_prediction
python src/data_generator.py
jupyter notebook
# Then start the API:
cd api && uvicorn main:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

---

## 💡 The Honest Portfolio Philosophy

Three projects produced perfect model scores. In every case the root
cause was identified immediately, realistic performance estimated from
industry benchmarks, and the limitation documented clearly.

Two projects produced critical segment failures (HNI R²=0.074 in CLV,
student R²=-0.178). Rather than hiding them, the READMEs document the
cause and provide concrete improvement roadmaps.

The insurance project's gain attribution showed 54% of the improvement
over the premium baseline was a pricing correction any actuary could
replicate with a single rule — not a novel ML discovery.

This pattern — being suspicious of your own best results and honest
about your worst — is what separates senior data scientists from people
who just report numbers.

---

## 📈 Progress Tracker

| Domain | Projects Done | Planned |
|---|---|---|
| Ride Sharing | 5 | 5 ✅ |
| Finance | 3 | 4 |
| Healthcare | 0 | 3 |
| **Total** | **8** | **12** |

---

*Last updated: November 2026. Updated regularly as new projects are completed.*