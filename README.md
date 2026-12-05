# Credit Card Fraud Detection

Machine learning model that flags fraudulent card transactions, built to catch as much fraud as possible while keeping false alarms on genuine customers low. It compares three models, measures them with metrics suited to rare events, and sets the decision threshold by business cost rather than the default 0.5.

## Data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group, Kaggle)

- 284,807 card transactions by European cardholders over two days in September 2013
- 492 frauds: **0.17%** of transactions
- `V1`-`V28` are PCA components of confidential features; `Time` and `Amount` are raw

The data is not included in this repo. Download `creditcard.csv` from Kaggle and put it in a `data/` folder.

## Approach

1. **Exploration:** class imbalance, amount distribution by class, fraud rate by hour of day
2. **Feature engineering:** log of amount; hour of day encoded with sine and cosine so that 23:00 sits next to 00:00
3. **Time-based split:** trained on the first 80% of transactions in time (227,845 rows, 417 frauds) and tested on the latest 20% (56,962 rows, 75 frauds), as a live model would be used. A random split would let the model learn from the future.
4. **Models:** logistic regression (baseline), random forest and XGBoost. Class imbalance is handled with class weights (`class_weight`, `scale_pos_weight`) rather than resampling.
5. **Evaluation:** ROC-AUC, Gini, PR-AUC and the KS statistic. With only 0.17% fraud, accuracy is meaningless: predicting "genuine" for everything is 99.8% accurate.
6. **Gains table:** how much fraud is caught when only the riskiest transactions are reviewed
7. **Cost-based threshold:** chosen to minimise total cost (missed fraud plus review cost)

## Results (test set: latest 20% of transactions)

| Model | ROC-AUC | Gini | PR-AUC | KS |
|---|---|---|---|---|
| Logistic regression | 0.985 | 0.971 | 0.760 | 0.889 |
| **Random forest** | 0.977 | 0.954 | **0.823** | **0.892** |
| XGBoost | 0.985 | 0.971 | 0.787 | 0.876 |

All three models rank fraud well (ROC-AUC 0.98). Random forest is the best on PR-AUC, the metric that matters most when fraud is rare, so it is used for the business analysis below.

![ROC and PR curves](images/roc_pr_curves.png)

### Gains table (random forest)

| Riskiest transactions reviewed | Transactions | Fraud caught | Share of all fraud | Precision |
|---|---|---|---|---|
| Top 0.1% | 56 | 53 | 70.7% | 94.6% |
| Top 0.5% | 284 | 67 | 89.3% | 23.6% |
| Top 2% | 1,139 | 68 | 90.7% | 6.0% |
| Top 10% | 5,696 | 71 | 94.7% | 1.2% |

Reviewing just the riskiest **0.1%** of transactions catches **71%** of all fraud, and the riskiest 0.5% catches 89%.

### Cost-based threshold

Assumptions: a missed fraud costs its transaction amount; every flagged transaction costs 10 to review.

| | Total cost |
|---|---|
| No model (all fraud missed) | 7,729 |
| Model at default threshold 0.50 | 4,225 |
| **Model at cost-optimal threshold 0.30** | **3,091** |

At threshold 0.30 the model catches **58 of 75 frauds (77% recall)** with **84% precision**: only 11 false alarms among 56,887 genuine transactions. Total cost falls **60%** against no model, and 27% against the default threshold.

![Confusion matrix](images/confusion_matrix.png)

### What drives the model

`V14`, `V10`, `V4`, `V17` and `V12` carry most of the signal (XGBoost gain importance). Log amount and hour of day also contribute.

![Feature importance](images/feature_importance.png)

## Limitations

- The data covers two days only, so the test period is short (75 frauds) and the metrics have wide uncertainty.
- The threshold is chosen on the test set; in production it would be tuned on a separate validation period.
- `V1`-`V28` are anonymised, so the drivers cannot be explained in business terms.
- The review cost of 10 is an assumption; the notebook lets you change it.

## How to run

```bash
pip install -r requirements.txt
```

1. Download `creditcard.csv` from Kaggle into `data/`.
2. Open `fraud_detection.ipynb` in VS Code (Jupyter extension) or Jupyter, and run all cells.

Charts are saved to `images/` and result tables to `results/`.

## Tools

Python: pandas, NumPy, scikit-learn, XGBoost, SciPy, Matplotlib, Seaborn
