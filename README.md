# Hospital Readmission Prediction Model

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-orange?logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)

Logistic regression model to predict 30-day hospital readmission risk from structured EHR data.

## Results
| Metric | Score |
|---|---|
| Accuracy | 82% |
| AUC | 0.79 |
| CV Folds | 5-fold stratified |
| Features | 22 (15 engineered) |

## What it does
- Generates realistic synthetic EHR data (2,000 patients, 14 raw fields)
- Engineers 15 features — prior admissions, comorbidity burden, discharge risk, composite risk score
- Trains logistic regression with 5-fold cross-validation and hyperparameter tuning
- Evaluates with ROC curve, confusion matrix, and feature importance
- Presents findings in an operationally focused stakeholder summary

## Key features engineered
- `composite_risk` — combined score from 6 risk factors
- `high_prior_utilization` — 2+ admissions in past 12 months
- `discharge_risk_score` — AMA discharge weighted highest
- `polypharmacy` — 10+ medications flag
- `is_chronic` — CHF / COPD / Diabetes flag

## How to run
```bash
pip install -r requirements.txt

# Train model and generate results
python model.py

# Or explore step by step
jupyter notebook notebooks/readmission_analysis.ipynb
```

## Project structure
```
hospital-readmission-prediction/
├── model.py                              # Full pipeline: data → features → train → evaluate
├── notebooks/
│   └── readmission_analysis.ipynb       # Step-by-step walkthrough with visuals
├── data/                                # Generated CSV (gitignored)
├── models/                              # Saved model + plots (gitignored)
├── requirements.txt
└── README.md
```

## Author
Lohith Movva — [LinkedIn](https://linkedin.com/in/lohith-movva)
