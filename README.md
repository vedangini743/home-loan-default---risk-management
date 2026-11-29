# home-loan-default---risk-management
An end-to-end machine learning project that predicts home loan default risk using applicant financial data. Includes data preprocessing, model training and comparison, hyperparameter tuning, and Flask API deployment to support data-driven lending decisions.

# Home Credit Default Risk Prediction

## 1. Project Overview
This project develops an end-to-end machine learning solution to predict the likelihood of a loan applicant defaulting on a loan (`TARGET = 1`) versus repaying on time (`TARGET = 0`). The objective is to help financial institutions accurately assess credit risk, make data-driven lending decisions, and reduce potential financial losses.

## 2. Business Problem
Financial institutions face the challenge of identifying applicants who may struggle to repay their loans without rejecting creditworthy borrowers. Traditional rule-based assessment methods often fail to capture complex behavioral patterns spread across millions of historical credit card, installment, and external bureau records. This project leverages multi-table feature engineering and gradient-boosted machine learning to estimate applicant default probability.

## 3. Project Objectives
* Analyse applicant financial, demographic, and credit history data across **7 relational tables (~2.43 GB / 40M+ rows)**.
* Perform exploratory data analysis (EDA) to uncover key risk patterns and class imbalance.
* Preprocess data using memory-efficient techniques (`float32`/`int32` downcasting, sequential aggregation, and garbage collection).
* Engineer domain-specific repayment capacity ratios and historical delinquency features.
* Train and benchmark multiple machine learning algorithms (**Logistic Regression**, **Random Forest**, and **Tuned LightGBM**).
* Compare models using **ROC-AUC** and **F1-Score** to select the best model for production.
* Develop and test a real-time prediction REST API using **Flask**.
* Document and version-control the complete project on **GitHub**.

## 4. Dataset
The project uses the **Home Credit Default Risk** dataset (`307,511` loan applicants in the primary table):
* `application_train.csv` — Primary applicant demographic, income, and loan application features (`TARGET` variable).
* `bureau.csv` — Previous credits reported to the Credit Bureau by other financial institutions.
* `bureau_balance.csv` — Monthly balances of previous Credit Bureau credits (linked via `SK_ID_BUREAU`).
* `previous_application.csv` — Previous loan applications submitted to Home Credit (linked via `SK_ID_CURR`).
* `installments_payments.csv` — Repayment history for previously disbursed Home Credit loans (`13.6M+` rows).
* `POS_CASH_balance.csv` — Monthly balance snapshots of previous point-of-sale and cash loans.
* `credit_card_balance.csv` — Monthly balance snapshots of previous credit cards held with Home Credit.

All auxiliary tables are aggregated to the customer level (`SK_ID_CURR`) and merged sequentially into the master training table.

## 5. Tools & Technologies
* **Language:** Python 3
* **Data Processing & Optimization:** Pandas, NumPy, Garbage Collector (`gc`)
* **Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn, LightGBM, Joblib
* **Deployment & API Testing:** Flask, Requests
* **Version Control:** Git, GitHub

## 6. Project Workflow
1. **Data Loading:** Memory-safe loading using `usecols` and numeric downcasting (`float32`/`int32`).
2. **Data Inspection:** Checking dataset shapes (`307,511` rows), data types, missing values, and target imbalance (`91.9%` repaid vs. `8.1%` default).
3. **Exploratory Data Analysis (EDA):** Analyzing default rates across applicant age, income ratios, and historical payment delays.
4. **Data Cleaning:** Replacing the `DAYS_EMPLOYED = 365243` administrative sentinel anomaly with `NaN`.
5. **Feature Engineering:** Creating financial stress ratios (`CREDIT_INCOME_PERCENT`, `ANNUITY_INCOME_PERCENT`, `CREDIT_TERM`) and customer-level delinquency metrics (`DAYS_PAST_DUE`, `PAYMENT_DIFF`).
6. **Data Preprocessing:** One-hot encoding categorical columns (`pd.get_dummies`), sanitizing feature names, and performing an **80/20 stratified train-validation split**.
7. **Model Training:** Training Logistic Regression (baseline), Random Forest, and Tuned LightGBM with `class_weight='balanced'`.
8. **Model Evaluation & Comparison:** Benchmarking models via **ROC-AUC**, **F1-Score**, **ROC Curves**, and **Confusion Matrix**.
9. **Best Model Selection:** Selecting **Tuned LightGBM** for production based on superior ROC-AUC, native `NaN` handling, and fast inference.
10. **Model Saving:** Serializing the trained model (`home_loan_model.pkl`) and exact feature schema (`model_columns.pkl`) via `joblib`.
11. **Flask API Development:** Building `app.py` with a `/predict` POST endpoint returning JSON risk decisions.
12. **Testing:** Validating real-time predictions over HTTP (`http://localhost:5000/predict`).
13. **Git & GitHub Documentation:** Publishing reproducible code, visual artifacts, and structured documentation.

## 7. Exploratory Data Analysis
![EDA Overview](images/1_eda_overview.png)
* **Severe Class Imbalance:** Only **8.1%** of applicants default (`TARGET = 1`), while **91.9%** repay on time (`TARGET = 0`), requiring stratified splitting and balanced class weights.
* **Age & Risk Distribution:** Younger loan applicants exhibit noticeably higher default density compared to older, more established borrowers.
* **Repayment Behavior:** Customers with higher average days past due (`DAYS_PAST_DUE`) on historical installments show a substantially higher likelihood of defaulting on new loans.

## 8. Data Preprocessing & Challenges Handled
* **Memory Management (~2.43 GB across 7 files):** Loaded tables sequentially one at a time, filtered non-essential columns (`usecols`), downcast numeric types (`float64` → `float32`), and freed intermediate DataFrames (`del` + `gc.collect()`).
* **Anomaly & Missing Value Treatment:** Replaced `DAYS_EMPLOYED = 365243` (~1,000 years placeholder for pensioners/unemployed) with `NaN`. Leveraged LightGBM's native missing-value splitting (preserving missingness as an informative signal) while applying zero-imputation + `StandardScaler` for the linear baseline.
* **Encoding & Splitting:** Applied one-hot encoding (`pd.get_dummies`) to categorical features and split data **80% Train / 20% Validation** (`stratify=y`, `random_state=42`).

## 9. Model Training & Evaluation
Three distinct model families were trained and evaluated on the 20% stratified validation set (`61,503` applicants) using **ROC-AUC** (primary metric for imbalanced credit risk) and **F1-Score**:
1. **Logistic Regression (Baseline):** Linear benchmark providing interpretability, but limited in capturing non-linear interactions across multi-table features.
2. **Random Forest Classifier:** Ensemble tree model capturing non-linear patterns, though requiring manual imputation and higher memory overhead.
3. **Tuned LightGBM Classifier (Selected for Production):** Gradient-boosted decision tree (`n_estimators=500`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.8`, `class_weight='balanced'`) achieving the highest ROC-AUC and fastest inference speed.

## 10. Results
### ROC-AUC Curve Comparison
![ROC Curve](images/2_roc_comparison.png)

### Top 10 Default Predictors
![Top Features](images/3_top_features.png)

### Validation Confusion Matrix
![Confusion Matrix](images/4_confusion_matrix.png)

* **Key Observations:** External credit bureau scores (`EXT_SOURCE`), engineered repayment capacity ratios (`CREDIT_TERM`, `ANNUITY_INCOME_PERCENT`), and historical installment delays (`DAYS_PAST_DUE`) emerged as the strongest predictors of default risk.

## 11. Deployment
The final **Tuned LightGBM** model is deployed locally as a REST API using **Flask** (`app.py`):
* **Model & Schema Loading:** Loads `home_loan_model.pkl` and `model_columns.pkl` at startup, automatically aligning incoming JSON fields via `.reindex(columns=model_cols, fill_value=0)`.
* **Endpoint:** `POST http://localhost:5000/predict`
* **Live API Test Output:**
  ![Live API Test](images/5_api_demo.png)
  ```json
  {
    "default_probability": 0.5075,
    "risk_decision": "High Risk (Reject)"
  }
  ```

## 12. Project Structure
```text
home-credit-default-risk/
├── home loan project.ipynb   # Complete EDA, feature engineering, model comparison & evaluation
├── app.py                    # Flask REST API for real-time default risk prediction
├── images/                   # Exported EDA, ROC-AUC, feature importance & API screenshots
│   ├── 1_eda_overview.png
│   ├── 2_roc_comparison.png
│   ├── 3_top_features.png
│   ├── 4_confusion_matrix.png
│   └── 5_api_demo.png
└── README.md                 # Project documentation
```

## 13. How to Run the Project
1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com<your-username>/home-credit-default-risk.git
   cd home-credit-default-risk
   pip install pandas numpy matplotlib seaborn scikit-learn lightgbm flask joblib requests
   ```
2. **Train the model & generate artifacts:**
   Download the Home Credit dataset from Kaggle, update `base_path` in `home loan project.ipynb`, and run all cells to generate `home_loan_model.pkl` and `model_columns.pkl`.
3. **Start the Flask API server:**
   ```bash
   python app.py
   ```
4. **Test a live prediction:**
   Send a `POST` request with applicant JSON features to `http://localhost:5000/predict`.

## 14. Conclusion
This project demonstrates an end-to-end credit risk pipeline capable of processing **40M+ multi-table financial records** on standard hardware and serving real-time loan risk predictions. By combining domain repayment ratios with historical delinquency aggregations, the **Tuned LightGBM** model significantly improves default detection over a linear baseline while remaining lightweight enough for low-latency API deployment.

Don't reply
