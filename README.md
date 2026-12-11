# Credit Risk Modeling

- **Goal:** Assess the creditworthiness of loan applicants by predicting their probability of default.
- **Internship:** 3-Month Data Analytics Internship, Codec Technologies
- **Author:** Mehul Chafekar

## Project files
| File | Description |
|------|-------------|
| `Credit_Risk_Modeling.ipynb` | Full project: EDA, SMOTE, models, evaluation, tuning, SHAP, lending decisions |
| `german_credit_data.csv` | Dataset converted from the OpenML ARFF file |
| `german_credit_data.arff` | Original file downloaded from OpenML |
| `requirements.txt` | Python libraries used |

## Dataset
German Credit (Statlog) dataset, UCI Machine Learning Repository (1994), accessed through OpenML (dataset ID 31, `credit-g`):
- OpenML: https://www.openml.org/d/31
- UCI: https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)

1,000 loan applicants, 20 features and a good/bad credit label (30% bad). I downloaded the `.arff` file from OpenML and converted it to CSV in Section 3 of the notebook. This project does not use LendingClub data, which is much larger.

## Methodology
1. EDA: default rate by category, age, loan size and duration, correlations
2. Feature engineering: `credit_per_month` (repayment burden)
3. Imbalanced data handled with **SMOTE** (training data only, inside each cross-validation fold)
4. Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting (baseline vs SMOTE)
5. Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices, ROC curves, 5-fold cross-validation
6. Tuning: RandomizedSearchCV on Gradient Boosting
7. Explainability: **SHAP** and permutation importance
8. Business use: risk bands (Approve / Review / Reject) and a cost-based threshold (a missed defaulter costs 5x a rejected good borrower, from the dataset documentation)

## Results (test set with SMOTE, threshold 0.5)
| Model | Accuracy | Precision | Recall | ROC-AUC | CV ROC-AUC |
|-------|----------|-----------|--------|---------|------------|
| Logistic Regression | 0.755 | 0.565 | 0.800 | 0.800 | 0.778 |
| Decision Tree | 0.605 | 0.393 | 0.583 | 0.651 | 0.699 |
| Random Forest | 0.755 | 0.600 | 0.550 | 0.788 | 0.792 |
| Gradient Boosting | 0.805 | 0.678 | 0.667 | 0.807 | 0.791 |
| Gradient Boosting (tuned) | 0.755 | 0.590 | 0.600 | 0.801 | n/a |

- Logistic Regression, Random Forest and Gradient Boosting perform similarly. With only 200 test applicants, the differences between them are small.
- SMOTE raised recall for all models (Gradient Boosting 0.53 to 0.67). ROC-AUC changed little or fell (Decision Tree 0.697 to 0.651, Random Forest 0.815 to 0.788), so SMOTE mainly changed how many applicants were flagged as risky. Tuning did not improve test performance.
- Lowest-cost threshold at a 5:1 cost ratio is 0.2, giving recall 0.80 and precision 0.45 on the test set.
- Actual default rate by risk band on the test set: Low 15.0%, Medium 27.9%, High 70.5%.

## Key findings
- Applicants with an overdrawn checking account default 49.3% of the time, against 11.7% for those with no checking account.
- Default rate rises with loan duration, from 21.2% (up to 12 months) to 51.7% (over 36 months).
- Applicants aged 25 or under default 42.1%, against about 24% for ages 36-55.
- Checking account status is the most important feature in both permutation importance and SHAP.

## How to run
```
pip install -r requirements.txt
jupyter notebook Credit_Risk_Modeling.ipynb
```
Place the `.arff` file (or `german_credit_data.csv`) in the same folder as the notebook.
