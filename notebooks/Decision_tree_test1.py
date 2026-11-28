
# Data4Good - Tempe 911 Priority Prediction
# Decision Tree Classification Model

# 1. Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

np.random.seed(42)

output_dir = Path("outputs_dt")
output_dir.mkdir(exist_ok=True)


# 2. Load training dataset

df = pd.read_csv("train.csv", low_memory=False)

print("Original observations:", len(df))


# 3. Data cleaning

cols = [
    "Priority",
    "InitialCaseTypeGroup",
    "CallReceivedType",
    "OccurrenceHour",
    "OccurrenceWeekday",
    "OccurrenceMonth",
    "Zone"
]

df_clean = df.dropna(subset=cols).copy()

# Remove categories with fewer than 15 observations

for col in [
    "InitialCaseTypeGroup",
    "CallReceivedType",
    "Zone"
]:
    counts = df_clean[col].value_counts()
    valid_categories = counts[counts >= 15].index

    df_clean = df_clean[
        df_clean[col].isin(valid_categories)
    ]

df_clean["Priority"] = df_clean["Priority"].astype(int)

print("Cleaned observations:", len(df_clean))
print("Removed observations:", len(df) - len(df_clean))

print("\nPriority Distribution:")
print(df_clean["Priority"].value_counts().sort_index())


# 4. Define dependent and independent variables

features = [
    "InitialCaseTypeGroup",
    "CallReceivedType",
    "OccurrenceHour",
    "OccurrenceWeekday",
    "OccurrenceMonth",
    "Zone"
]

categorical = [
    "InitialCaseTypeGroup",
    "CallReceivedType",
    "OccurrenceWeekday",
    "OccurrenceMonth",
    "Zone"
]

X = df_clean[features].copy()
y = df_clean["Priority"]

# One-hot encoding

X = pd.get_dummies(
    X,
    columns=categorical,
    dtype=int
)


# 5. Training and validation split

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining observations:", len(X_train))
print("Validation observations:", len(X_val))


# 6. Decision Tree model

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight=None,
    random_state=42
)

print("\nTraining Decision Tree Model...")

model.fit(X_train, y_train)

print("Training Complete!")


# 7. Generate predictions

y_pred = model.predict(X_val)

y_train_pred = model.predict(X_train)


# 8. Model evaluation

train_accuracy = accuracy_score(
    y_train,
    y_train_pred
)

accuracy = accuracy_score(y_val, y_pred)

precision = precision_score(
    y_val,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_val,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_val,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_val,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\nDECISION TREE PERFORMANCE")
print("--------------------------------")
print(f"Training Accuracy:   {train_accuracy:.4f}")
print(f"Validation Accuracy: {accuracy:.4f}")
print(f"Macro Precision:     {precision:.4f}")
print(f"Macro Recall:        {recall:.4f}")
print(f"Macro F1-score:      {f1:.4f}")
print(f"Weighted F1-score:   {weighted_f1:.4f}")

print("\nClassification Report:")

print(classification_report(
    y_val,
    y_pred,
    zero_division=0
))


# 9. Confusion matrix

labels = sorted(y.unique())

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=labels
)

print("\nConfusion Matrix:")

print(pd.DataFrame(
    cm,
    index=labels,
    columns=labels
))

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("Decision Tree - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    output_dir / "decision_tree_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 10. Normalized confusion matrix

cm_normalized = confusion_matrix(
    y_val,
    y_pred,
    labels=labels,
    normalize="true"
)

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm_normalized,
    display_labels=labels
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format=".2f"
)

plt.title("Decision Tree - Normalized Confusion Matrix")
plt.tight_layout()

plt.savefig(
    output_dir / "decision_tree_normalized_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 11. Feature importance

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Most Important Features:")
print(importance.head(15).to_string(index=False))

importance.head(15).sort_values(
    "Importance"
).plot(
    kind="barh",
    x="Feature",
    y="Importance",
    figsize=(10, 7),
    legend=False
)

plt.title("Decision Tree - Top 15 Features")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    output_dir / "decision_tree_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

importance.to_csv(
    output_dir / "decision_tree_feature_importance.csv",
    index=False
)


# 12. Visualize Decision Tree

plt.figure(figsize=(24, 12))

plot_tree(
    model,
    feature_names=X_train.columns.tolist(),
    class_names=[str(c) for c in model.classes_],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=9
)

plt.title("Decision Tree - First Three Levels")
plt.tight_layout()

plt.savefig(
    output_dir / "decision_tree_visualization.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 13. Save model performance

results = pd.DataFrame({
    "Model": ["Decision Tree"],
    "Training_Observations": [len(X_train)],
    "Validation_Observations": [len(X_val)],
    "Training_Accuracy": [train_accuracy],
    "Accuracy": [accuracy],
    "Macro_Precision": [precision],
    "Macro_Recall": [recall],
    "Macro_F1": [f1],
    "Weighted_F1": [weighted_f1]
})

results.to_csv(
    output_dir / "decision_tree_results.csv",
    index=False
)


# 14. Save classification report

report = pd.DataFrame(
    classification_report(
        y_val,
        y_pred,
        output_dict=True,
        zero_division=0
    )
).transpose()

report.to_csv(
    output_dir / "decision_tree_classification_report.csv"
)


# 15. Save validation predictions

predictions = pd.DataFrame({
    "PrimaryKey": df_clean.loc[y_val.index, "PrimaryKey"],
    "Actual_Priority": y_val,
    "Predicted_Priority": y_pred
})

predictions.to_csv(
    output_dir / "decision_tree_validation_predictions.csv",
    index=False
)


# 16. Decision Tree complexity

print("\nDecision Tree Complexity")
print("Tree Depth:", model.get_depth())
print("Number of Leaves:", model.get_n_leaves())

print("\nAccuracy Difference:")
print(f"{train_accuracy - accuracy:.4f}")


# 17. Final results

print("\nFINAL MODEL RESULTS")
print(results.to_string(index=False))

print("\nAll results have been saved to outputs_dt/")
print("Decision Tree Model Completed!")
