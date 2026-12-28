# 💳 Credit Risk Prediction Model — CodeAlpha ML Internship (Task 1)

![Python](https://img.shields.io/badge/Python-3.10+-2C3E50?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Pipeline-008080?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20German%20Credit-2E7D32?style=for-the-badge)

A clean, leak-free machine learning workflow built to evaluate an applicant's creditworthiness (Creditworthy vs. High Risk) using historical financial data. Developed for *Task 1* of the *CodeAlpha Machine Learning Internship*.

---

## 🎯 Objectives
- Automatically fetch and cache the *UCI Statlog German Credit dataset* (id=144) locally with zero paid API keys.
- Engineer stability features (log_credit_amount and duration_to_age_ratio) to reduce skewness and capture loan-duration burden.
- Prevent data leakage with a ColumnTransformer preprocessing pipeline.
- Benchmark *Logistic Regression, **Decision Tree, and **Random Forest* using *5-fold Stratified Cross-Validation*.

---

## 📂 Repository Structure
text
CodeAlpha_Credit_Risk_Predictor/
├── .gitignore
├── requirements.txt
├── credit_risk_pipeline.py
├── results_comparison.csv
├── model_roc_curves.png
├── best_model_cm.png
├── top_features_importance.png
└── README.md


---

## 🚀 How to Run Locally
bash
git clone [https://github.com/](https://github.com/)Prasanna24kumar/CodeAlpha_Credit_Risk_Predictor.git
cd CodeAlpha_Credit_Risk_Predictor
pip install -r requirements.txt
python credit_risk_pipeline.py


---

## 📈 Results Summary
> Exact values from `results_comparison.csv` after running `credit_risk_pipeline.py`.

| Model | CV ROC-AUC | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.8004 | 0.7963 | 0.9214 | 0.8543 | 0.7889 |
| Logistic Regression | 0.784 | 0.8522 | 0.7 | 0.7686 | 0.758 |
| Decision Tree | 0.6867 | 0.82 | 0.5857 | 0.6833 | 0.6655 |
---

## 🖼️ Visualizations

### 1. ROC Curve Comparison
![ROC Curve Comparison](model_roc_curves.png)

### 2. Confusion Matrix (Best Model)
![Confusion Matrix](best_model_cm.png)

### 3. Top Predictive Features (Random Forest)
![Feature Importance](top_features_importance.png)

---

## 🏆 Acknowledgments
- Built as *Task 1* of the *CodeAlpha Machine Learning Internship*.
- Dataset sourced from the *UCI Machine Learning Repository* (Statlog German Credit Data).