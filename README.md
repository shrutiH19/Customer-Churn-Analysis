# Customer Churn Analysis — Telecom Dataset

Predicting customer churn using SQL-style analysis, exploratory data analysis, and machine learning classification models. Built to identify key churn drivers and surface actionable retention strategies.

---

## Project Overview

Customer churn is one of the most costly problems in subscription-based businesses. This project analyzes a telecom dataset of **3,333 customers** across 20 features to:

- Identify which customer segments are most likely to churn
- Build and compare predictive models (Logistic Regression vs Random Forest)
- Translate model outputs into concrete business recommendations

---

## Dataset

- **Records:** 3,333 customers
- **Features:** 20 (demographics, services, billing, contract type)
- **Target:** Churn (Yes/No) — 24.5% churn rate
- **Source:** Synthetic dataset generated to mirror real telecom churn patterns

Key features: `tenure`, `MonthlyCharges`, `Contract`, `InternetService`, `TechSupport`, `PaymentMethod`

---

## Key Findings

| Segment | Churn Rate |
|---|---|
| Month-to-month contract | 35.1% |
| One-year contract | 13.4% |
| Two-year contract | 9.4% |
| Fiber optic customers | 27.9% |
| Tenure > 36 months | ~10% |

**Top churn drivers:** Contract type, tenure, tech support absence, payment method (electronic check), fiber optic service.

---

## Models

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 75.7% | 0.736 |
| Random Forest | 75.6% | 0.713 |

**Logistic Regression** was selected as the preferred model — comparable accuracy with better interpretability, making it more actionable for business stakeholders.

---

## Business Recommendations

1. **Target month-to-month customers** with contract upgrade incentives — they churn at 3.7x the rate of two-year contract holders
2. **Bundle tech support** into onboarding for new fiber optic customers — high service + no support = high churn risk
3. **Launch loyalty programs** at the 12–24 month mark — before customers hit the churn-risk window
4. **Review fiber optic pricing** against competitor benchmarks to address price-driven churn

---

## Project Structure

```
customer-churn-analysis/
│
├── telecom_churn.csv          # Dataset
├── churn_analysis.py          # Full analysis script
├── eda_charts.png             # EDA visualizations
├── model_evaluation.png       # ROC curve, confusion matrix, feature importance
└── README.md
```

---

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `Matplotlib` · `Seaborn`

---

## How to Run

```bash
git clone https://github.com/yourusername/customer-churn-analysis
cd customer-churn-analysis
pip install -r requirements.txt
python churn_analysis.py
```

---

## Author

**Shruti Harsh**  
[LinkedIn](https://linkedin.com/in/shruti-harsh-b64963345) · hshruti68@gmail.com
