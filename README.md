# Disease Prediction from Medical Data (Heart Disease)

CodeAlpha Machine Learning Internship - Task 4

## Objective
Predict the possibility of heart disease in a patient using structured medical data and classification techniques.

## Dataset
UCI Heart Disease dataset (via the `ucimlrepo` package).
- Features: age, sex, chest pain type, resting blood pressure, cholesterol, max heart rate, etc.
- Target: 0 = no disease, 1 = disease

## Steps
1. Loaded the data and checked missing values
2. Split into 80% training and 20% testing
3. Preprocessing: filled missing values, scaled numbers, one-hot encoded categories
4. Trained 4 models: Logistic Regression, SVM, Random Forest, XGBoost
5. Compared them using Accuracy, Precision, Recall, F1-score and ROC-AUC
6. Selected the best model using 5-fold cross-validation

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | [..] | [..] | [..] | [..] | [..] |
| SVM | [..] | [..] | [..] | [..] | [..] |
| Random Forest | [..] | [..] | [..] | [..] | [..] |
| XGBoost | [..] | [..] | [..] | [..] | [..] |

Best model: **[model name]**

![Confusion Matrix](confusion_matrix.png)

## How to Run
```
pip install ucimlrepo xgboost scikit-learn pandas matplotlib
python disease_prediction.py
```
Or open the notebook in Google Colab and run all cells.

## Tools
Python, Pandas, Scikit-learn, XGBoost, Matplotlib

## Disclaimer
This is a learning project and not for real medical diagnosis.
