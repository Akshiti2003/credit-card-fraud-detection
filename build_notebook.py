"""Builds fraud_detection.ipynb. Run once: python build_notebook.py"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# Credit Card Fraud Detection

**Goal:** catch fraudulent card transactions while keeping false alarms on genuine customers low.

**Data:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group): 284,807 transactions by European cardholders over two days in September 2013, of which 492 are fraud (0.17%). `V1`-`V28` are PCA components of confidential features; `Time` (seconds from the first transaction) and `Amount` are raw.

**Approach**
1. Explore the data and the class imbalance
2. Engineer features: log amount and hour of day
3. Split by time: train on the earlier 80% of transactions, test on the latest 20%, as a live model would be used
4. Train logistic regression (baseline), random forest and XGBoost, handling imbalance with class weights
5. Compare on metrics suited to rare events: ROC-AUC, PR-AUC, KS and Gini
6. Build a gains table (how much fraud the riskiest 1%, 2%, 5% of transactions capture)
7. Choose the decision threshold that minimises cost: missed fraud versus the cost of reviewing false alarms""")

code("""import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, confusion_matrix, classification_report)
from scipy.stats import ks_2samp
from xgboost import XGBClassifier

RANDOM_STATE = 42
os.makedirs("images", exist_ok=True)
os.makedirs("results", exist_ok=True)
sns.set_theme(style="whitegrid")""")

md("## 1. Load and explore")
code("""# Download creditcard.csv from Kaggle (see README) into data/
DATA_PATH = next((p for p in ["data/creditcard.csv", "../data/archive/creditcard.csv"] if os.path.exists(p)),
                 "data/creditcard.csv")
df = pd.read_csv(DATA_PATH)
print(df.shape)
print(df["Class"].value_counts())
print(f"Fraud rate: {df['Class'].mean():.4%}")
print("Missing values:", df.isna().sum().sum(), "| duplicate rows:", df.duplicated().sum())""")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=df, x=np.log1p(df["Amount"]), hue="Class", stat="density",
             common_norm=False, bins=50, ax=axes[0])
axes[0].set_title("Transaction amount (log scale) by class")
axes[0].set_xlabel("log(1 + amount)")
hour = (df["Time"] // 3600) % 24
(df.assign(hour=hour).groupby("hour")["Class"].mean() * 100).plot(kind="bar", ax=axes[1], color="#c0392b")
axes[1].set_title("Fraud rate by hour of day (%)")
axes[1].set_xlabel("Hour")
plt.tight_layout(); plt.savefig("images/eda.png", dpi=120); plt.show()

print(df.groupby("Class")["Amount"].describe().round(2))""")

md("## 2. Feature engineering")
code("""df["log_amount"] = np.log1p(df["Amount"])
df["hour"] = (df["Time"] // 3600) % 24
# hour is cyclical (23 is next to 0), so encode it on a circle
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

FEATURES = [f"V{i}" for i in range(1, 29)] + ["log_amount", "hour_sin", "hour_cos"]
print(len(FEATURES), "features")""")

md("""## 3. Time-based train/test split
A random split would let the model see the future. Here the model trains on the first 80% of transactions in time and is tested on the last 20%.""")
code("""df = df.sort_values("Time").reset_index(drop=True)
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
X_train, y_train = train[FEATURES], train["Class"]
X_test, y_test = test[FEATURES], test["Class"]
print(f"Train: {len(train):,} rows, {y_train.sum()} fraud ({y_train.mean():.3%})")
print(f"Test:  {len(test):,} rows, {y_test.sum()} fraud ({y_test.mean():.3%})")

scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)""")

md("## 4. Train models")
code("""pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic regression": LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
    "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                            n_jobs=-1, random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr",
                             n_jobs=-1, random_state=RANDOM_STATE),
}

scores = {}
for name, model in models.items():
    Xtr, Xte = (X_train_s, X_test_s) if name == "Logistic regression" else (X_train, X_test)
    model.fit(Xtr, y_train)
    scores[name] = model.predict_proba(Xte)[:, 1]
    print("trained:", name)""")

md("""## 5. Compare models
- **ROC-AUC:** how well the model ranks fraud above genuine transactions
- **PR-AUC:** precision vs recall; the most informative metric when fraud is only 0.17% of transactions
- **KS:** the largest gap between the score distributions of fraud and genuine transactions
- **Gini** = 2 × ROC-AUC − 1, common in credit and fraud risk""")
code("""rows = []
for name, s in scores.items():
    auc = roc_auc_score(y_test, s)
    rows.append({"Model": name,
                 "ROC-AUC": auc,
                 "Gini": 2 * auc - 1,
                 "PR-AUC": average_precision_score(y_test, s),
                 "KS": ks_2samp(s[y_test == 1], s[y_test == 0]).statistic})
metrics = pd.DataFrame(rows).set_index("Model").round(4)
metrics.to_csv("results/model_comparison.csv")
metrics""")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, s in scores.items():
    fpr, tpr, _ = roc_curve(y_test, s)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, s):.3f})")
    p, r, _ = precision_recall_curve(y_test, s)
    axes[1].plot(r, p, label=f"{name} (PR-AUC {average_precision_score(y_test, s):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision")
for ax in axes: ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("images/roc_pr_curves.png", dpi=120); plt.show()""")

md("""## 6. Gains table
If analysts can review only the riskiest transactions, how much fraud do they catch? Transactions in the test set are ranked by the best model's score.""")
code("""best = metrics["PR-AUC"].idxmax()
print("Best model by PR-AUC:", best)
s = scores[best]
order = np.argsort(-s)
y_sorted = y_test.values[order]
gains = []
for pct in [0.1, 0.25, 0.5, 1, 2, 5, 10]:
    n = int(len(s) * pct / 100)
    caught = y_sorted[:n].sum()
    gains.append({"Top % reviewed": pct, "Transactions": n, "Fraud caught": int(caught),
                  "Share of all fraud (%)": round(100 * caught / y_test.sum(), 1),
                  "Precision (%)": round(100 * caught / n, 1),
                  "Lift": round((caught / n) / y_test.mean(), 1)})
gains = pd.DataFrame(gains)
gains.to_csv("results/gains_table.csv", index=False)
gains""")

md("""## 7. Cost-based threshold
The default 0.5 cut-off ignores business costs. Assumptions (change them to test other cases):
- a **missed fraud** costs the transaction amount
- a **false alarm** costs a fixed review and customer-friction cost of 10 (same currency as `Amount`)
- a **caught fraud** also costs the review, 10

The threshold that minimises total cost on the test set is chosen.""")
code("""REVIEW_COST = 10
amount = test["Amount"].values
thresholds = np.linspace(0.01, 0.99, 99)

def total_cost(t):
    flag = s >= t
    missed = (~flag) & (y_test.values == 1)
    return amount[missed].sum() + REVIEW_COST * flag.sum()

costs = np.array([total_cost(t) for t in thresholds])
t_best = thresholds[costs.argmin()]
no_model_cost = amount[y_test.values == 1].sum()   # every fraud missed
print(f"Cost with no model (all fraud missed): {no_model_cost:,.0f}")
print(f"Cost at threshold 0.50:               {total_cost(0.5):,.0f}")
print(f"Lowest cost at threshold {t_best:.2f}:       {costs.min():,.0f}")
print(f"Saving vs no model: {100 * (1 - costs.min() / no_model_cost):.1f}%")

plt.figure(figsize=(7, 4))
plt.plot(thresholds, costs)
plt.axvline(t_best, color="r", ls="--", label=f"best threshold {t_best:.2f}")
plt.title(f"Total cost by threshold ({best})"); plt.xlabel("Threshold"); plt.ylabel("Cost")
plt.legend(); plt.tight_layout(); plt.savefig("images/cost_threshold.png", dpi=120); plt.show()""")

code("""pred = (s >= t_best).astype(int)
cm = confusion_matrix(y_test, pred)
print(classification_report(y_test, pred, digits=3))
plt.figure(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Genuine", "Fraud"], yticklabels=["Genuine", "Fraud"])
plt.title(f"Confusion matrix at threshold {t_best:.2f}"); plt.ylabel("Actual"); plt.xlabel("Predicted")
plt.tight_layout(); plt.savefig("images/confusion_matrix.png", dpi=120); plt.show()

pd.DataFrame({"threshold": [t_best], "review_cost": [REVIEW_COST],
              "cost_no_model": [no_model_cost], "cost_at_0.5": [total_cost(0.5)],
              "cost_best": [costs.min()], "TN": [cm[0, 0]], "FP": [cm[0, 1]],
              "FN": [cm[1, 0]], "TP": [cm[1, 1]]}).to_csv("results/threshold_result.csv", index=False)""")

md("## 8. What drives the model")
code("""xgb = models["XGBoost"]
imp = pd.Series(xgb.get_booster().get_score(importance_type="gain")).sort_values(ascending=False).head(15)
plt.figure(figsize=(7, 5))
imp.sort_values().plot(kind="barh", color="#2c7fb8")
plt.title("XGBoost feature importance (gain), top 15"); plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=120); plt.show()
imp.round(1)""")

md("""## 9. Conclusions
See the README for the results summary. Limitations:
- The data covers only two days, so the time-based test set is the second half of the second day.
- `V1`-`V28` are anonymised PCA components, so the drivers cannot be explained in business terms.
- The cost assumptions are illustrative; a real threshold would use actual review costs and fraud losses.""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "fraud_detection.ipynb")
print("wrote fraud_detection.ipynb")
