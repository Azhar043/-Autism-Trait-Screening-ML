"""
Autism Trait Screening - beginner-friendly machine learning project
Run: python autism_screening.py
Place Autism_traits_data(2).csv in the same folder as this script.
This is an educational classification exercise, NOT a clinical diagnostic tool.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, ConfusionMatrixDisplay,
                             RocCurveDisplay, confusion_matrix)
from sklearn.inspection import permutation_importance

# 1. Load the CSV file.
data = pd.read_csv("Autism_traits_data.csv")
ID_COLUMN = "CASE_NO_PATIENT'S"
TARGET = "ASD_traits"

# 2. Convert the target label into numbers: Yes=1, No=0.
data[TARGET] = data[TARGET].astype(str).str.strip().str.lower().map(
    {"yes": 1, "no": 0}
)
if data[TARGET].isna().any():
    raise ValueError("ASD_traits must contain only Yes and No labels.")

# 3. Separate input features (X) from the target (y).
# The case number is removed because it identifies a row; it is not a
# behavioural or developmental characteristic.
X = data.drop(columns=[ID_COLUMN, TARGET]).copy()
y = data[TARGET].astype(int)

# 4. Clean category text: remove spaces and make capitalization consistent.
# Missing values remain missing so that the imputer can handle them.
for column in X.select_dtypes(include="object").columns:
    X[column] = X[column].apply(
        lambda value: str(value).strip().title() if pd.notna(value) else np.nan
    )

# 5. Identify numeric and categorical columns automatically.
numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
categorical_columns = [c for c in X.columns if c not in numeric_columns]

# 6. Build preprocessing steps.
# Numeric: replace missing age with median and standardize its scale.
# Categorical: replace missing values with the most common category,
# then convert categories into binary indicator columns (one-hot encoding).
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("one_hot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# 7. Split data before fitting preprocessing/model steps.
# Stratification keeps the Yes/No proportions similar in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 8. Compare a simple linear model with two tree ensembles.
models = {
    "Logistic regression": LogisticRegression(
        max_iter=2000, class_weight="balanced"
    ),
    "Random forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced",
        random_state=42, n_jobs=1
    ),
    "Extra trees": ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced",
        random_state=42, n_jobs=1
    )
}

# 9. Use five-fold stratified cross-validation on training data only.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
for name, estimator in models.items():
    pipeline = Pipeline([("preprocessing", preprocessor),("model", estimator)])
    scores = cross_validate(pipeline, X_train, y_train, cv=cv,
    scoring={"auc": "roc_auc", "accuracy": "accuracy", "f1": "f1"},n_jobs=1)
    results.append({"Model": name,"Mean CV ROC-AUC": scores["test_auc"].mean(),
        "Mean CV accuracy": scores["test_accuracy"].mean(),"Mean CV F1": scores["test_f1"].mean()})
results = pd.DataFrame(results).sort_values(
    "Mean CV ROC-AUC", ascending=False
)
print("\nCross-validation comparison:")
print(results.to_string(index=False))
results.to_csv("model_comparison.csv", index=False)

# 10. Select the model with the highest mean cross-validation ROC-AUC.
best_name = results.iloc[0]["Model"]
best_estimator = models[best_name]
final_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", best_estimator)
])
final_model.fit(X_train, y_train)

# 11. Evaluate once on the held-out test set.
predictions = final_model.predict(X_test)
probabilities = final_model.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, predictions)

print("\nSelected model:", best_name)
print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
print("Precision:", round(precision_score(y_test, predictions), 3))
print("Sensitivity:", round(recall_score(y_test, predictions), 3))
print("Specificity:", round(recall_score(y_test, predictions, pos_label=0), 3))
print("F1-score:", round(f1_score(y_test, predictions), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 3))

# 12. Save predictions, model, and figures for later review.
test_output = X_test.copy()
test_output["Actual_ASD_traits"] = y_test.values
test_output["Predicted_ASD_traits"] = predictions
test_output["Predicted_probability_ASD_traits_Yes"] = probabilities
test_output.to_csv("test_predictions.csv", index=False)
joblib.dump(final_model, "autism_screening_model.joblib")

# Confusion matrix
ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=["No", "Yes"]
).plot(cmap="Blues", colorbar=False)
plt.title("Confusion matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

# ROC curve
RocCurveDisplay.from_predictions(y_test, probabilities)
plt.title("ROC curve")
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=300)
plt.show()

# Permutation importance: how much ROC-AUC falls when a feature is shuffled.
importance = permutation_importance(
    final_model, X_test, y_test, n_repeats=5,
    random_state=42, scoring="roc_auc"
)
importance_table = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": importance.importances_mean
}).sort_values("Importance", ascending=False)
print("\nPermutation feature importance:")
print(importance_table.to_string(index=False))
importance_table.to_csv("feature_importance.csv", index=False)

print("\nFinished. Review the results and limitations before interpreting them.")
