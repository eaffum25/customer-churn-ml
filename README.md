\# Telco Customer Churn Prediction \& Retention Tool



An end-to-end machine learning system that predicts which telecom customers are at risk of churning, explains the key factors behind each score with SHAP, and recommends targeted retention actions through an interactive Streamlit web app.



> \*\*Live Demo:\*\* \_\[Add your Streamlit Community Cloud URL here after deploying]\_



!\[Streamlit App Preview](images/app\_demo.png)



\## Business Problem

Acquiring a new telecom customer costs far more than retaining an existing one. With roughly \*\*26.5%\*\* of customers churning in this dataset (IBM Telco Customer Churn, 7,043 rows), blindly optimizing for accuracy is misleading—predicting "No Churn" for everyone still achieves 73.5% accuracy while missing every lost customer.



This project frames churn prediction around \*\*ranking quality (ROC-AUC / PR-AUC)\*\* and \*\*business-driven risk tiers\*\*, so retention teams can match intervention cost to churn risk.



\## Key EDA Findings

\- \*\*Contract commitment is the strongest loyalty lever:\*\* Month-to-month customers churn at \*\*42.7%\*\*, compared to \*\*11.3%\*\* on one-year contracts and \*\*2.8%\*\* on two-year contracts.

\- \*\*Fiber optic customers churn more than twice as often as DSL:\*\* \*\*41.9%\*\* (Fiber optic) vs. \*\*19.0%\*\* (DSL) vs. \*\*7.4%\*\* (no internet).

\- \*\*Early tenure is the danger zone:\*\* Churned customers averaged \*\*18.0 months\*\* of tenure, compared to \*\*37.6 months\*\* for customers who stayed.



\## Modeling Approach \& Results

Data was split using a stratified 80/20 train/test split (\*\*5,634 train / 1,409 test\*\*), keeping all preprocessing (`StandardScaler` + `OneHotEncoder`) inside a Scikit-Learn `Pipeline` to prevent data leakage. Class imbalance was handled with `class\_weight="balanced"` and XGBoost's `scale\_pos\_weight = 2.77` computed strictly from the training set.



| Model | Precision (Churn) | Recall (Churn) | F1 (Churn) | ROC-AUC | PR-AUC |

| :--- | :---: | :---: | :---: | :---: | :---: |

| \*\*XGBoost (Selected)\*\* | 0.5112 | 0.7914 | 0.6212 | \*\*0.8462\*\* | \*\*0.6639\*\* |

| Random Forest | 0.5211 | 0.7914 | 0.6285 | 0.8427 | 0.6495 |

| Logistic Regression (Baseline) | 0.5043 | 0.7834 | 0.6136 | 0.8415 | 0.6325 |



\*\*Why XGBoost?\*\* Although Random Forest edged ahead on F1 at the default `0.50` cutoff, XGBoost achieved the best threshold-independent ranking scores (\*\*ROC-AUC 0.8462\*\* and \*\*PR-AUC 0.6639\*\*). Because `scale\_pos\_weight` shifts raw probabilities upward, tuning the decision threshold unlocked stronger F1 (\*\*0.637\*\* at `0.624` on the Precision-Recall curve; \*\*0.6340\*\* at `0.62`).



\## Threshold Strategy (Three Risk Tiers)

Instead of a rigid binary cutoff, the app uses two thresholds grounded in test-set trade-offs (1,409 customers, 374 actual churners):



| Threshold | Precision | Recall | Caught Churners (TP) | Missed Churners (FN) | False Alarms (FP) | Business Use |

| :---: | :---: | :---: | :---: | :---: | :---: | :--- |

| `0.40` | 0.477 | 0.845 | 316 | 58 | 346 | \*\*Medium Risk cutoff\*\* — low-cost automated outreach |

| `0.50` | 0.511 | 0.791 | 296 | 78 | 283 | Default midpoint baseline |

| `0.65` | 0.607 | 0.660 | 247 | 127 | 160 | \*\*High Risk cutoff\*\* — targeted discounts \& calls |



\## Explainability (SHAP)

!\[Top Drivers of Customer Churn (SHAP)](images/shap\_summary.png)



\- \*\*Contract \& Tenure:\*\* Month-to-month contracts and short tenure push risk sharply higher, while two-year contracts and long tenure strongly protect against churn.

\- \*\*Billing \& Service Gaps:\*\* High monthly charges, Fiber optic service, and missing `OnlineSecurity` or `TechSupport` add-ons increase churn risk—making add-on bundling a high-value retention lever.

\- \*\*Payment Friction:\*\* Electronic check users show higher churn risk than customers on automatic payment methods.



\## Project Structure

```text

customer-churn-ml/

├── app.py                  # Interactive Streamlit app with live per-customer SHAP

├── src/

│   └── train.py            # Reproducible training script saving the fitted pipeline

├── models/

│   └── churn\_pipeline.joblib

├── images/

│   └── shap\_summary.png    # Global SHAP summary plot (+ optional app\_demo.png)

├── 01\_eda.ipynb            # Exploratory data analysis \& cleaning

├── 02\_modeling.ipynb       # Model comparison, threshold tuning \& SHAP

├── requirements.txt

└── README.md

```



\## How to Run Locally

```bash

git clone \[https://github.com/](https://github.com/)<your-username>/customer-churn-ml.git

cd customer-churn-ml

python -m venv venv

venv\\Scripts\\activate      # On Mac/Linux: source venv/bin/activate

pip install -r requirements.txt

streamlit run app.py

```



To retrain the model, download the IBM Telco Customer Churn dataset from Kaggle into `data/WA\_Fn-UseC\_-Telco-Customer-Churn.csv` and run:

```bash

python src/train.py

```

