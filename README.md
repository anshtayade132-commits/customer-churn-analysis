# Customer Churn Analysis: Segments, Drivers and Retention Impact

**Notebook:** [`notebooks/churn_analysis.ipynb`](notebooks/churn_analysis.ipynb) (renders on GitHub) | **HTML version:** `index.html` (host with GitHub Pages)

## Summary

A telecom company loses 26.5% of its customers (1,867 of 7,043), about **$1.75M a year** in recurring revenue.
This analysis finds who churns, why, whom to contact first, and what retention actions are worth.

- **Who churns:** month-to-month customers churn at 48.3% (one-year 12.3%, two-year 4.4%). Customers in their first 6 months churn at 55.1% versus 8.2% after 4+ years.
- **Likely drivers:** fibre internet (37.3% vs DSL 21.2%), electronic-check payment (41.0% vs 19.9% on automatic bank transfer) and no tech support (32.4% vs 25.1% among internet customers). A model confirms these hold after controlling for the other factors.
- **High-risk segment:** month-to-month + fibre + no tech support + electronic check is 7.3% of customers, churns at 74.0% and holds 20.2% of all churners.
- **Who to contact first:** a logistic regression (test ROC-AUC 0.876) puts 54.5% of churners in the top 20% of scored customers. The High tier churns at 72% versus 4.7% in the Low tier.
- **Retention recommendations** (annual impact; conservative case halves the model's effect, ROI = net impact / programme cost):

| Action | Programme cost | Net impact (model) | Net impact (conservative) | ROI (conservative) |
|---|---|---|---|---|
| Autopay migration ($5 credit, 30% uptake) | $3,120 | $49,045 | $22,962 | 7.4x |
| Annual-contract offer (10% discount, 20% uptake) | $52,249 | $95,126 | $21,438 | 0.4x |
| Free tech support + security for 6 months (50% uptake) | $58,650 | $72,019 | $6,685 | 0.1x |
| **Total (overlapping customers, approximate)** | **$114,019** | **$216,190** | **$51,085** | **0.4x** |

Autopay migration has the best return. The annual-contract offer has the largest absolute impact but should be tested with smaller discounts and targeted at the High-risk tier; the tech support bundle is marginal as designed.

> **About the data.** The dataset is synthetic: it has the same 20 columns as the public IBM / Kaggle *Telco Customer Churn* dataset (gender omitted on purpose) and is generated with a fixed seed by `scripts/generate_data.py`. Numbers are illustrative; the method is what this project demonstrates. To run it on the real Kaggle file, place it in `data/` and change `DATA_FILE` in the notebook.
> The impact estimates are model-based associations, not proven causal effects, and should be validated with A/B tests.

## What the notebook covers

1. Data cleaning (text-typed TotalCharges with blanks, redundant categories, duplicate checks)
2. Size of the problem (churn rate, revenue at risk)
3. Segment analysis with charts and a tenure x contract heat map
4. Driver modelling: logistic regression (odds ratios) vs gradient boosting, hold-out test and 5-fold cross-validation, permutation importance
5. Risk scoring with out-of-fold probabilities, risk tiers and a gains chart
6. Retention scenarios with cost, uptake assumptions and a conservative case
7. Recommendations, limitations and A/B test next steps

## Repository structure

```
index.html                         notebook exported as a web page
notebooks/churn_analysis.ipynb     full analysis with outputs
data/telco_churn_synthetic.csv     dataset
images/                            charts used in the analysis
outputs/customer_risk_scores.csv   churn probability and risk tier per customer
outputs/churn_analysis_summary.xlsx  Excel workbook: overview, segments, risk tiers, scenarios, top 500 at risk
outputs/retention_scenarios.csv    scenario table
scripts/                           generate_data.py, build_notebook.py
requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
python scripts/generate_data.py
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/churn_analysis.ipynb
```

## Skills demonstrated

Python (pandas, scikit-learn, matplotlib), data cleaning, segmentation, logistic regression and model evaluation
(ROC-AUC, precision/recall, cross-validation), risk scoring and gains analysis, scenario modelling with financial impact, Excel reporting, and translating analysis into recommendations.

## Author

Ansh Tayade | anshtayade132@gmail.com
