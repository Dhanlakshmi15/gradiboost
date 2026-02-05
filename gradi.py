Implementing and Evaluating Gradient Boosting (Scikit-learn)

Tasks Covered:
1. Synthetic data generation + EDA
2. Gradient Boosting model training
3. Hyperparameter tuning
4. Baseline comparison
5. Feature importance analysis

Expected Deliverables:
- Runnable Python code
- Text-based analysis output
- Feature importance interpretation
"""

# =========================
# 1. Imports
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

# =========================
# 2. Data Generation
# =========================
X, y = make_classification(
    n_samples=1000,
    n_features=15,
    n_informative=6,
    n_redundant=4,
    n_clusters_per_class=2,
    flip_y=0.03,
    class_sep=1.2,
    random_state=42
)

feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
df = pd.DataFrame(X, columns=feature_names)
df["Target"] = y

# =========================
# 3. Exploratory Data Analysis (EDA)
# =========================
print("\n===== Exploratory Data Analysis ====")
print("Dataset Shape:", df.shape)
print("\nClass Distribution:")
print(df["Target"].value_counts(normalize=True))

print("\nStatistical Summary:")
print(df.describe().T[["mean", "std", "min", "max"]])

# =========================
# 4. Train/Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# =========================
# 5. Baseline Models
# =========================
print("\n===== Baseline Models ====")

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

print("Logistic Regression Accuracy:",
      accuracy_score(y_test, lr_preds))

# Single Decision Tree
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X_train, y_train)
dt_preds = dt.predict(X_test)

print("Decision Tree Accuracy:",
      accuracy_score(y_test, dt_preds))

# =========================
# 6. Gradient Boosting Model
# =========================
print("\n===== Gradient Boosting (Initial) ====")

gb = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    subsample=1.0,
    random_state=42
)

gb.fit(X_train, y_train)
gb_preds = gb.predict(X_test)

print("Initial GB Accuracy:",
      accuracy_score(y_test, gb_preds))

# =========================
# 7. Hyperparameter Tuning
# =========================
print("\n===== Hyperparameter Tuning ====")

param_grid = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [2, 3, 4]
}

grid = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_gb = grid.best_estimator_
best_preds = best_gb.predict(X_test) # Corrected: predict on X_test

print("Best Parameters Found:")
print(grid.best_params_)

print("Tuned GB Accuracy:",
      accuracy_score(y_test, best_preds))

# =========================
# 8. Final Model Comparison
# =========================
print("\n===== Final Model Comparison ====")
print(f"Logistic Regression Accuracy: {accuracy_score(y_test, lr_preds):.3f}")
print(f"Decision Tree Accuracy:      {accuracy_score(y_test, dt_preds):.3f}")
print(f"Tuned Gradient Boosting:     {accuracy_score(y_test, best_preds):.3f}")

print("\nClassification Report (Tuned GB):")
print(classification_report(y_test, best_preds))

# =========================
# 9. Feature Importance Analysis
# =========================
importances = best_gb.feature_importances_
indices = np.argsort(importances)[::-1]

print("\n===== Feature Importance (Top 5) ====") # Added closing parenthesis
===== Exploratory Data Analysis =====
Dataset Shape: (1000, 16)

Class Distribution:
Target
1    0.502
0    0.498
Name: proportion, dtype: float64

Statistical Summary:
                mean       std       min        max
Feature_0  -0.025741  1.042751 -3.922400   2.992811
Feature_1  -1.212153  1.240373 -5.329490   3.018202
Feature_2   0.027491  0.973282 -3.138515   2.824220
Feature_3  -0.049263  0.994422 -2.946904   3.377383
Feature_4   0.033566  0.993516 -3.688365   3.529055
Feature_5   0.632850  1.690341 -5.646468   6.006373
Feature_6  -0.494057  1.907066 -8.044223   5.666089
Feature_7   0.854766  2.772993 -7.595508   9.508264
Feature_8   0.005406  1.906875 -5.362097   5.579806
Feature_9  -0.046184  1.004327 -3.601085   2.865212
Feature_10 -0.076207  1.942324 -5.722664   5.726213
Feature_11  0.345697  3.040121 -9.577753  12.762864
Feature_12  1.208538  2.635261 -7.280912   9.722887
Feature_13  0.461881  2.361907 -7.550744   6.873901
Feature_14  0.049511  1.835200 -6.474085   5.266045
Target      0.502000  0.500246  0.000000   1.000000

===== Baseline Models =====
Logistic Regression Accuracy: 0.832
Decision Tree Accuracy: 0.844

===== Gradient Boosting (Initial) =====
Initial GB Accuracy: 0.896

===== Hyperparameter Tuning =====
Best Parameters Found:
{'learning_rate': 0.1, 'max_depth': 4, 'n_estimators': 200}
Tuned GB Accuracy: 0.9

===== Final Model Comparison =====
Logistic Regression Accuracy: 0.832
Decision Tree Accuracy:      0.844
Tuned Gradient Boosting:     0.900

Classification Report (Tuned GB):
              precision    recall  f1-score   support

           0       0.88      0.92      0.90       125
           1       0.92      0.88      0.90       125

    accuracy                           0.90       250
   macro avg       0.90      0.90      0.90       250
weighted avg       0.90      0.90      0.90       250


===== Feature Importance (Top 5) =====
