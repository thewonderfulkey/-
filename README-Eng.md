# Customer Churn Prediction Project

## Project Overview
This project aims to predict customer churn based on historical customer data. The goal is to identify which customers are likely to churn, which are not, and estimate their churn probability. Model performance is evaluated primarily using ROC-AUC.

---

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

- Conducted a step-by-step analysis from data structure and univariate distributions to relationships with the target variable (Churn)
- Identified key factors influencing churn, including:
  - Contract type
  - Tenure
  - Monthly charges

---

### 2. Feature Engineering & Baseline Model

- Applied Weight of Evidence (WOE) binning and Information Value (IV) for feature selection (retaining variables with IV > 0.02)
- Built a baseline model using Logistic Regression
- Evaluated model performance on the validation set using:
  - ROC-AUC
  - ROC Curve
  - F1-score

---

### 3. Advanced Model Optimization

- Developed an XGBoost model to improve predictive performance
- Performed additional feature engineering:
  - Tenure grouping
  - Interaction features
- Applied techniques such as early stopping to prevent overfitting
- Optimized the model using ROC-AUC as the primary evaluation metric

---

## Key Takeaway

The project demonstrates a complete machine learning workflow:

**EDA → Feature Engineering → Baseline Model → Boosting Model**

with a strong focus on optimizing model ranking performance (ROC-AUC).
