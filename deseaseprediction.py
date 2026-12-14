#pip install ucimlrepo xgboost

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from ucimlrepo import fetch_ucirepo
from xgboost import XGBClassifier

# 1. Load data
data = fetch_ucirepo(id=45)  # UCI Heart Disease
X = data.data.features
y = (data.data.targets.iloc[:, 0] > 0).astype(int)  # 0 = no disease, 1 = disease

# 2. Explore
print(X.head())
print("Missing values:\n", X.isna().sum())
print("Class counts:\n", y.value_counts())

# 3. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 4. Preprocess
categorical = ["cp", "restecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]
preprocess = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])

# 5. Train and compare
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                             random_state=42),
}

results, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    fitted[name] = pipe
    results.append({"Model": name, "CV ROC-AUC": cv,
                    "Accuracy": accuracy_score(y_test, pred),
                    "Precision": precision_score(y_test, pred),
                    "Recall": recall_score(y_test, pred),
                    "F1": f1_score(y_test, pred),
                    "Test ROC-AUC": roc_auc_score(y_test, proba)})

table = pd.DataFrame(results).sort_values("CV ROC-AUC", ascending=False)
print(table.round(3).to_string(index=False))

# 6. Best model (chosen by cross-validation, not by test score)
best = table.iloc[0]["Model"]
ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test)
plt.title(best)
plt.savefig("confusion_matrix.png")
plt.show()

# 7. Predict for one patient
patient = X_test.iloc[[0]]
risk = fitted[best].predict_proba(patient)[0, 1]
print(patient.to_string(index=False))
print(f"Estimated possibility of heart disease: {risk:.1%}")