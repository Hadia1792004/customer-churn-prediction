# Customer Churn Prediction

A beginner-friendly machine learning project that predicts whether a telecom customer is likely to leave (churn) or stay.

**[Try the live app](https://hadia-churn-prediction.streamlit.app)**

The final model is a class-balanced Logistic Regression. On a held-out test set of 1,409 customers, it caught **293 of the 374 customers who left (78.3% recall)**. About half of the customers it flags actually leave (50.4% precision).

## Objective

A company that knows which customers may leave can contact them first. Missing a customer who leaves usually costs more than contacting one who would have stayed, so this project focuses on **recall** while keeping a reasonable balance with precision (F1-score).

## Dataset

- **Name:** Telco Customer Churn, an IBM sample dataset
- **Source:** [IBM GitHub repository](https://github.com/IBM/telco-customer-churn-on-icp4d), also available on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers and 21 columns
- **Target:** `Churn` (Yes = left, No = stayed)
- **Class balance:** 73.46% No, 26.54% Yes

The dataset describes a **fictional** telecom company. It is useful for learning, but the results do not represent a real business.

| Group | Columns |
|---|---|
| ID (not used for training) | `customerID` |
| Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Phone and internet | `PhoneService`, `MultipleLines`, `InternetService` |
| Add-on services | `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Account | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod` |
| Charges | `MonthlyCharges`, `TotalCharges` |

## Technologies

Python, Google Colab, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Joblib and Streamlit.

## Project files

| File | What it is |
|---|---|
| `customer_churn_prediction.ipynb` | Full notebook with code and outputs |
| `telco_churn.csv` | Dataset |
| `churn_model.joblib` | Trained pipeline (preprocessing and model) |
| `app.py` | Streamlit web app |
| `requirements.txt` | Libraries needed by the web app |
| `*.png` | Charts created by the notebook |

When you run the notebook, it creates its own `data`, `images` and `models` folders.

## Workflow

1. **Explore:** found 11 blank `TotalCharges` values, all for customers with 0 months of tenure. There were no duplicate rows.
2. **Clean:** converted `TotalCharges` to numbers, filled the 11 blanks with 0 and dropped `customerID`.
3. **Split:** 80% training (5,634 customers) and 20% testing (1,409), keeping the same churn ratio in both.
4. **Preprocess:** scaled numeric columns and one-hot encoded categorical columns.
5. **Analyze:** explored churn patterns using the training data only.
6. **Train and compare:** tested four algorithms with 5-fold cross-validation.
7. **Improve:** tuned each model with `GridSearchCV`, including class weights where supported.
8. **Test:** evaluated the chosen model on the test set.
9. **Save and predict:** saved the full pipeline and built a prediction function that checks its input.

**Avoiding data leakage:** preprocessing is inside a scikit-learn `Pipeline`, so it learns only from the data used for training. The final model was chosen before looking at the test results.

## Key findings

Churn rates in the training data:

| Group | Higher churn | Lower churn |
|---|---|---|
| Contract | Month-to-month: 42.7% | Two year: 2.9% |
| Internet service | Fiber optic: 42.1% | DSL: 18.7% |
| Tech support (internet customers) | Without: 41.8% | With: 15.2% |
| Senior citizen | Yes: 41.1% | No: 23.7% |
| Gender | Female: 26.6% | Male: 26.4% |

Customers who left had a median tenure of 10 months, compared with 38 months for those who stayed. These are patterns, not proven causes.

![Churn rate by contract and services](churn_by_services.png)

![Churn rate by contract and tenure](contract_tenure_heatmap.png)

## Model comparison

### Before tuning (5-fold cross-validation)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.802 | 0.653 | 0.544 | 0.594 | 0.846 |
| Decision Tree | 0.728 | 0.487 | 0.486 | 0.487 | 0.651 |
| Random Forest | 0.787 | 0.629 | 0.481 | 0.545 | 0.822 |
| KNN | 0.763 | 0.558 | 0.515 | 0.536 | 0.778 |
| Always "No" (baseline) | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |

**Why accuracy is not enough:** always predicting "No" gives 73.5% accuracy but never finds a customer who leaves.

### After tuning (5-fold cross-validation)

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.518 | 0.803 | 0.629 | 0.846 |
| Decision Tree | 0.512 | 0.803 | 0.625 | 0.830 |
| Random Forest | 0.530 | 0.790 | 0.634 | 0.848 |
| KNN | 0.620 | 0.581 | 0.600 | 0.832 |

Random Forest had the highest F1-score by 0.005, which is smaller than the normal variation between folds. Logistic Regression was chosen because it performs about the same, is easier to explain and has slightly higher recall.

## Final test results

| Logistic Regression | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Before improvement | 0.806 | 0.657 | 0.559 | 0.604 | 0.842 |
| After improvement | 0.738 | 0.504 | 0.783 | 0.614 | 0.841 |

![Confusion matrices before and after improvement](before_after_confusion.png)

The improved model caught 84 more customers who left (293 instead of 209), but false alarms rose from 109 to 288. F1-score rose only slightly and ROC-AUC stayed about the same. The change came from class balancing, as the best `C` value was the default.

## How to run

### Google Colab

1. Open [Google Colab](https://colab.research.google.com).
2. Choose **File → Upload notebook** and select `customer_churn_prediction.ipynb`.
3. Choose **Runtime → Run all**.

The notebook downloads the dataset automatically.

### Jupyter Notebook

```bash
pip install pandas==2.2.3 scikit-learn==1.6.1 numpy matplotlib seaborn joblib notebook
jupyter notebook customer_churn_prediction.ipynb
```

Skip any cell that uses `google.colab`, as it only works in Colab.

### Web app

Use the [live app](https://hadia-churn-prediction.streamlit.app), or run it on your computer from the project folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app estimates total charges as tenure × monthly charges.

## Use the saved model

Run this from the project folder, using scikit-learn 1.6.1:

```python
import joblib
import pandas as pd

package = joblib.load("churn_model.joblib")

customer = pd.DataFrame([{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
    "Dependents": "No", "tenure": 3, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0, "TotalCharges": 210.0,
}])

risk_score = package["model"].predict_proba(customer)[0, 1]
prediction = "Likely to CHURN" if risk_score > package["threshold"] else "Likely to STAY"
print(f"{prediction} (risk score: {risk_score * 100:.1f} / 100)")
```

Output: `Likely to CHURN (risk score: 85.2 / 100)`

This customer is a made-up example. Only load Joblib files from sources you trust.

## Limitations

- The data describes a fictional company, so the model should not be used on real customers without retraining and testing on real data.
- About half of the customers flagged as likely to churn actually stay.
- The risk score is **not an exact probability**. Class balancing pushes scores up, so use it to rank customers.
- The model finds patterns, not causes.

## Future improvements

- Choose the threshold using the real costs of a missed customer and a false alarm.
- Calibrate the risk scores so they can be read as probabilities.
- Try gradient boosting models.
- Let the web app score many customers from a CSV file.
