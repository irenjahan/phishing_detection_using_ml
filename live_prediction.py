
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
from feature_extractor import extract_features
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# Load saved model and feature information
# --------------------------------------------------

model = joblib.load("xgb_phishing_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

PHISHING_THRESHOLD = 0.4


# --------------------------------------------------
# Load live dataset
# --------------------------------------------------

df = pd.read_csv("live_validation_dataset.csv")

print("Live dataset loaded.")
print(f"Total samples: {len(df)}")

print("\nActual class distribution:")
print(df["label"].value_counts())


# --------------------------------------------------
# Extract features using the SAME extractor
# used during model training
# --------------------------------------------------

feature_rows = []

for url in df["url"]:

    features = extract_features(url)

    feature_rows.append(features)


X_live = pd.DataFrame(feature_rows)

# Make sure columns are exactly the same as training
X_live = X_live.reindex(
    columns=feature_columns,
    fill_value=0
)

y_true = df["label"]


print("\nFeature extraction completed.")
print(f"Number of features: {X_live.shape[1]}")


# --------------------------------------------------
# Get prediction probabilities
# --------------------------------------------------

probabilities = model.predict_proba(X_live)


# --------------------------------------------------
# Find the probability belonging to class 0
# Class 0 = Phishing
# Class 1 = Legitimate
# --------------------------------------------------

phishing_class_index = list(model.classes_).index(0)

phishing_probabilities = probabilities[:, phishing_class_index]


# --------------------------------------------------
# Apply the same threshold used by the Flask app
# --------------------------------------------------

y_pred = (
    phishing_probabilities >= PHISHING_THRESHOLD
).astype(int)

# IMPORTANT:
# The above gives:
# True  -> 1
# False -> 0
#
# But our labels are:
# 0 = Phishing
# 1 = Legitimate
#
# Therefore we need to reverse the result.

y_pred = 1 - y_pred


# --------------------------------------------------
# Accuracy
# --------------------------------------------------

accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\n===================================")
print("LIVE VALIDATION RESULTS")
print("===================================")

print(
    f"\nAccuracy: {accuracy:.4f}"
)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# --------------------------------------------------
# Classification report
# --------------------------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Phishing",
            "Legitimate"
        ],
        digits=4
    )
)


# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

print("\nMatrix format:")
print("                 Predicted")
print("              Phishing  Legitimate")
print(f"Actual Phishing    {cm[0][0]:5d}      {cm[0][1]:5d}")
print(f"Actual Legitimate {cm[1][0]:5d}      {cm[1][1]:5d}")

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Phishing", "Legitimate"],
    yticklabels=["Phishing", "Legitimate"],
)

plt.title("Live Validation Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

# Save plot for thesis/documentation
plt.savefig("confusion_matrix_heatmap.png", dpi=300)
plt.show()
# --------------------------------------------------
# Save predictions
# --------------------------------------------------

df["predicted_label"] = y_pred

df["phishing_probability"] = (
    phishing_probabilities
)

df["predicted_class"] = df["predicted_label"].map({
    0: "Phishing",
    1: "Legitimate"
})

df.to_csv(
    "live_validation_results.csv",
    index=False
)


print(
    "\nDetailed predictions saved to "
    "live_validation_results.csv"
)