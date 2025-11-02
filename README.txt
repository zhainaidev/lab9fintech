RegTech Synthetic Dataset (2024-2025)

Files:
- customers.csv: 2,000 customers with KYC and baseline risk fields
- transactions.csv: 10,000 transactions with rule flags and a synthetic label (label_suspicious)
- alerts.csv: per-customer aggregation with a simple alert_priority score

Suggested tasks:
1) Load data (Pandas). Join transactions with customers by customer_id.
2) Feature engineering: use flags, amount, cross-border, customer risk to predict label_suspicious.
3) Train/test split by time (e.g., pre-2025-07-01 for train, after for test).
4) Models: LogisticRegression, RandomForest, XGBoost (if available). Evaluate ROC-AUC, PR-AUC, F1.
5) Visualizations (Matplotlib): class imbalance, top feature importances (model-dependent), trend of flags over time.
6) Compliance analysis: examine false positives / false negatives; sensitivity to thresholds; document risks & limitations.
7) Ethics & privacy: consider data minimization, explainability, retention, and fairness checks across countries.