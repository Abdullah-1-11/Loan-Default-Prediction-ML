# Loan Default Prediction using Machine Learning (LightGBM)

## 📌 Project Overview
This project focuses on predicting whether a customer will default on a loan within the next two years.  
It is based on a real-world **credit risk dataset** and demonstrates an **end-to-end machine learning workflow** — from raw data preprocessing to final predictions.

The project addresses an **imbalanced classification problem**, which is very common in banking and financial risk analysis.

This solution follows **industry best practices** and is suitable for real-world deployment.

---

## 🎯 Business Objective
Loan defaults cause significant financial losses to banks and lending institutions.  
The objective of this project is to:
- Identify **high-risk customers**
- Reduce loan default losses
- Support **data-driven credit decision-making**

---

## 🧠 Machine Learning Problem
- **Type:** Binary Classification  
- **Target Variable:** `SeriousDlqin2yrs`  
  - `1` → Customer defaulted within 2 years  
  - `0` → Customer did not default  

---
### 📊 Dataset Columns & Description

| Column Name | Description | Notes / Type |
|-------------|------------|--------------|
| `SeriousDlqin2yrs` | Target variable; indicates whether customer defaulted on loan within 2 years | Binary (0 = No Default, 1 = Default) |
| `RevolvingUtilizationOfUnsecuredLines` | Ratio of total balance on credit cards and personal lines of credit to total credit limit | Float, 0-1 |
| `age` | Age of the customer | Integer |
| `NumberOfTime30-59DaysPastDueNotWorse` | Number of times customer was 30-59 days past due on any account | Integer |
| `DebtRatio` | Monthly debt payments divided by monthly income | Float |
| `MonthlyIncome` | Monthly income of the customer | Float|
| `NumberOfOpenCreditLinesAndLoans` | Total number of open loans and lines of credit | Integer |
| `NumberOfTimes90DaysLate` | Number of times 90+ days late on any account | Integer |
| `NumberRealEstateLoansOrLines` | Number of mortgage or real estate loans | Integer |
| `NumberOfTime60-89DaysPastDueNotWorse` | Number of times 60-89 days past due on any account | Integer |
| `NumberOfDependents` | Number of dependents | Integer |
---

## 🛠️ Tools & Technologies
- Python  
- Pandas  
- Scikit-learn  
- LightGBM  
- Imbalanced-learn (SMOTE)  
- Matplotlib  
- Joblib  

---

## 🧹 Data Preprocessing
- Missing values handled using **median imputation**
- Irrelevant columns removed
- Feature scaling using **StandardScaler**
- Same preprocessing logic applied to training and testing data
- Clean, modular, reusable code structure

---

## ⚖️ Handling Imbalanced Data
The dataset is highly imbalanced (very few defaulters compared to non-defaulters).

To address this:
- **SMOTE (Synthetic Minority Oversampling Technique)** was applied
- Model evaluation focused on **F1 Score** instead of accuracy

---

## 🤖 Models Trained & Performance Comparison

| Model | Accuracy (%) | F1 Score (%) |
|------|-------------|--------------|
| Logistic Regression | ~75.55 | ~27.21 |
| KNN | ~77.08 | ~25.92 |
| Decision Tree | ~86.25 | ~31.28 |
| Random Forest | ~91.60 | ~35.24 |
| **LightGBM** | **~86.38** | **~38.35** |

---

## 🏆 Final Model Selection: **LightGBM**

### Why LightGBM?
- Achieved the **highest F1 Score**
- Maintains a better balance between **precision and recall**
- Efficient and fast on structured/tabular data
- Widely used in real-world credit risk modeling

📌 **Key Insight:**  
Although Random Forest achieved higher accuracy, **LightGBM was selected because accuracy is misleading for imbalanced datasets**.  
The **F1 Score better reflects real default detection performance**, which aligns with business objectives.

---

## 🔍 Hyperparameter Tuning (GridSearchCV)

GridSearchCV was applied to LightGBM.

### Observation:
- GridSearchCV produced **higher accuracy**
- But **F1 Score decreased**

### Final Decision:
- The project prioritizes **F1 Score over accuracy**
- Missing a defaulter is more costly than incorrectly flagging a safe customer

✅ Therefore, **manually selected parameters were retained** because they achieved a **better F1 Score**.

---

## 💾 Model Saving
- Trained LightGBM model saved using **Joblib**
- StandardScaler saved separately
- Ensures consistent preprocessing for future predictions

---

## 🔮 Prediction on New Data
- Loads the saved model and scaler
- Applies identical preprocessing steps
- Generates:
  - Loan default prediction (`0` or `1`)
  - Probability of default
- Outputs a clean CSV file for business use

---

## 📊 Visualizations
Matplotlib visualizations are saved in the `Visualization_Graphs/` folder:
- Age_Distribution_of_Defaulters.png
- Default_Probability_Distribution.png
- Defaulter_vs_Not_defaulter.png
- MonthlyIncome_vs_Default.png
- Predicted_Defaulters_vs_Not_defaulters.png

---

## ▶️ How to Run This Project

### 1️⃣ Install Dependencies
```
pip install -r requirements.txt
```
### 2️⃣ Train the Model
python Code/Train.py

### 3️⃣ Generate Predictions
python Code/prediction.py

### 4️⃣ Output

After running the prediction script, the following file will be created:

Data/`Predicted dataset.csv`


This file contains:

`Prediction` → Loan Default (0 = No Default, 1 = Default)

`Default_probability` → Risk score for each customer


## 📂 Project Structure
```text
Loan_Default_Prediction/
├── Code/
│   ├── train_data_cleaning.py
│   ├── test_data_cleaning.py
│   ├── Train.py
│   ├── grid_search.py
│   ├── prediction.py
│   └── Visualization.py
├── Data/
│   ├── GiveMeSomeCredit-training.csv
│   ├── GiveMeSomeCredit-testing.csv
│   └── Predicted dataset.csv
├── Models/
│   ├── Model.pkl
│   └── Standard_scaler.pkl
├── Visualization_Graphs/
│   ├── Age_Distribution_of_Defaulters.png
│   ├── Default_Probability_Distribution.png
│   ├── Defaulter_vs_Not_defaulter.png
│   ├── MonthlyIncome_vs_Default.png
│   └── Predicted_Defaulters_vs_Not_defaulters.png
├── README.md
└── requirements.txt
