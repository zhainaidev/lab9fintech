import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.preprocessing import StandardScaler

customers = pd.read_csv("customers.csv")
transactions = pd.read_csv("transactions.csv")
alerts = pd.read_csv("alerts.csv")

print("Loaded shapes:", customers.shape, transactions.shape, alerts.shape)

print("\nCustomers sample:")
print(customers.head())
print("\nTransactions sample:")
print(transactions.head())
print("\nAlerts sample:")
print(alerts.head())

print("\nMissing values:\n", customers.isnull().sum())
print(transactions.isnull().sum())
print(alerts.isnull().sum())

customers = customers.dropna(subset=["customer_id"])
transactions = transactions.dropna(subset=["transaction_id","customer_id","amount"])
alerts = alerts.dropna(subset=["alert_id","customer_id"])

for df, col in [(transactions, "time"), (alerts, "alert_time"), (customers, "signup_date")]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

tx_agg = transactions.groupby("customer_id").agg(
    tx_count = ("transaction_id","count"),
    tx_sum = ("amount","sum"),
    tx_mean = ("amount","mean"),
    tx_max = ("amount","max"),
    tx_std = ("amount","std")
).reset_index()

alerts_agg = alerts.groupby("customer_id").agg(
    alert_count = ("alert_id","count"),
    alert_severity_mean = ("severity","mean") if "severity" in alerts.columns else ("alert_id","count")
).reset_index()

df = customers.merge(tx_agg, on="customer_id", how="left").merge(alerts_agg, on="customer_id", how="left")

df[["tx_count","tx_sum","tx_mean","tx_max","tx_std","alert_count"]] = df[["tx_count","tx_sum","tx_mean","tx_max","tx_std","alert_count"]].fillna(0)

if "time" in transactions.columns:
    recent = transactions[transactions["time"] >= (transactions["time"].max() - pd.Timedelta(days=30))]
    recent_agg = recent.groupby("customer_id").agg(tx_30d_count=("transaction_id","count")).reset_index()
    df = df.merge(recent_agg, on="customer_id", how="left")
    df["tx_30d_count"] = df["tx_30d_count"].fillna(0)
else:
    df["tx_30d_count"] = 0

df["alerts_per_tx"] = df.apply(lambda r: r["alert_count"]/r["tx_count"] if r["tx_count"]>0 else 0, axis=1)

if "is_fraud" in transactions.columns:
    fraud_tx = transactions[transactions["is_fraud"]==1].groupby("customer_id").size().reset_index(name="fraud_count")
    df = df.merge(fraud_tx, on="customer_id", how="left")
    df["fraud_count"] = df["fraud_count"].fillna(0)
    df["target"] = df["fraud_count"].apply(lambda x: 1 if x>0 else 0)
else:

    df["target"] = df["alert_count"].apply(lambda x: 1 if x>=2 else 0)

print("\nFinal dataset shape:", df.shape)
print(df[["customer_id","tx_count","alert_count","tx_sum","alerts_per_tx","target"]].head())

features = ["tx_count","tx_sum","tx_mean","tx_max","tx_std","alert_count","tx_30d_count","alerts_per_tx"]
if "age" in df.columns:
    features.append("age")

if "gender" in df.columns:
    df = pd.get_dummies(df, columns=["gender"], drop_first=True)
    gender_cols = [c for c in df.columns if c.startswith("gender_")]
    features.extend(gender_cols)

X = df[features].fillna(0)
y = df["target"].astype(int)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:,1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_prob)

print("\nModel metrics:")
print(f"Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}, ROC AUC: {roc:.3f}")
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred, zero_division=0))

importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature importances:\n", importances)

plt.figure(figsize=(8,5))
sns.barplot(x=importances.values, y=importances.index)
plt.title("Feature importances")
plt.tight_layout()
plt.savefig("feature_importances.png")
plt.show()

from sklearn.metrics import roc_curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(6,4)); plt.plot(fpr,tpr,label=f"AUC={roc:.3f}"); plt.plot([0,1],[0,1],"k--")
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC curve"); plt.legend()
plt.savefig("roc_curve.png"); plt.show()

out = df.copy()
out["pred"] = np.nan

test_df = pd.DataFrame(X_test, columns=features)
test_df["y_true"] = y_test.values
test_df["y_pred"] = y_pred
test_df["y_prob"] = y_prob
test_df.to_csv("test_predictions.csv", index=False)
df.to_csv("customers_features.csv", index=False)
print("\nSaved customers_features.csv and test_predictions.csv")