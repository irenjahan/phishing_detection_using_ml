import pandas as pd
import joblib
import numpy as np
from collections import Counter
import seaborn as sns
import matplotlib.pyplot as plt
from pyexpat.errors import XML_ERROR_EXTERNAL_ENTITY_HANDLING
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

from feature_extractor import extract_features

# ========================================================
# 1. LOAD DATASETS & LABEL ENCODING
# ========================================================
label_mapping = {'legitimate': 1, 'phishing': 0}

print("Loading datasets...")
df = pd.read_csv("../phising_test.csv")[['URL', 'label']]
df['label'] = df['label'].map(label_mapping)
df = df.dropna(subset=['label'])

external_df = pd.read_csv("../traindataset.csv")[['URL', 'label']]

# 1. Clean missing values upfront
external_df = external_df.dropna(subset=['label'])

# 2. Convert text to lowercase string for mapping (only if labels are text)
if external_df['label'].dtype == object or isinstance(external_df['label'].iloc[0], str):
    # Standardize string labels and map them
    external_df['label'] = external_df['label'].astype(str).str.lower().str.strip()
    label_mapping = {'legitimate': 1, 'phishing': 0}
    external_df['label'] = external_df['label'].map(label_mapping)

# 3. Ensure labels are clean integers (1 or 0)
external_df = external_df.dropna(subset=['label'])
external_df['label'] = external_df['label'].astype(int)

print(f"Successfully loaded {len(external_df)} rows for external validation!")

# ========================================================
# 2. FEATURE EXTRACTION & ALIGNMENT
# ========================================================
print("Extracting features from training data...")
X = pd.DataFrame([extract_features(url) for url in df['URL']]).fillna(0)
y = df['label'].astype(int)

# Capture exact training feature names & order
feature_cols = X.columns.tolist()
joblib.dump(feature_cols, "feature_columns.pkl")
print(f"Saved {len(feature_cols)} feature columns to feature_columns.pkl")

print("Extracting features from external validation data...")
X_external = pd.DataFrame([extract_features(url) for url in external_df['URL']]).fillna(0)
y_external = external_df['label'].astype(int)

# Align external dataset to match training columns strictly
X_external = X_external.reindex(columns=feature_cols, fill_value=0)

# Train / Internal Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
cv_5fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# ========================================================
# 3. LOGISTIC REGRESSION
# ========================================================
print("\n--- Training Logistic Regression Pipeline ---")
lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=2000, random_state=42))
])
# 5-Fold CV
lr_cv_scores = cross_val_score(
    lr_pipeline, X_train, y_train, cv=cv_5fold, scoring="accuracy"
)
print(
    f"Logistic Regression 5-Fold CV Accuracy: {lr_cv_scores.mean():.4f} (±"
    f" {lr_cv_scores.std():.4f})"
)
lr_pipeline.fit(X_train, y_train)
lr_internal_preds = lr_pipeline.predict(X_test)
lr_internal_prods = lr_pipeline.predict_proba(X_test)[:, 1]
lr_auc = roc_auc_score(y_test, lr_internal_preds)
print("\n========== LOGISTIC REGRESSION INTERNAL EVALUATION ==========")
print("Accuracy Score:", accuracy_score(y_test, lr_internal_preds))
print(f"ROC AUC Score:  {lr_auc:.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, lr_internal_preds))
print(
    "Classification Report:\n",
    classification_report(
        y_test, lr_internal_preds, target_names=["phishing (0)", "legitimate (1)"]
    ),
)
lr_preds = lr_pipeline.predict(X_external)

lr_ext_probs = lr_pipeline.predict_proba(X_external)[:, 1]
lr_ex_auc = roc_auc_score(y_external, lr_ext_probs)
print("\n========== LOGISTIC REGRESSION EXTERNAL EVALUATION ==========")
print("Accuracy Score:", accuracy_score(y_external, lr_preds))
print(f"ROC AUC Score:  {lr_ex_auc:.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_external, lr_preds))
print("Classification Report:\n", classification_report(y_external, lr_preds))

joblib.dump(lr_pipeline, "lr_phishing_model.pkl")

# ========================================================
# 4. RANDOM FOREST
# ========================================================
print("\n--- Training Random Forest ---")
rf_model = RandomForestClassifier(n_estimators=150, random_state=42)
rf_cv_scores = cross_val_score(
    rf_model, X_train, y_train, cv=cv_5fold, scoring="accuracy"
)
print(
    f"Random Forest 5-Fold CV Accuracy: {rf_cv_scores.mean():.4f} (±"
    f" {rf_cv_scores.std():.4f})"
)
rf_model.fit(X_train, y_train)
rf_internal_preds = rf_model.predict(X_test)
rf_probs = rf_model.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, rf_probs)
print("\n========== RANDOM FOREST INTERNAL EVALUATION ==========")
print("Accuracy Score:", accuracy_score(y_test, rf_internal_preds))
print(f"ROC AUC Score:  {rf_auc:.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, rf_internal_preds))
print(
    "Classification Report:\n",
    classification_report(
        y_test, rf_internal_preds, target_names=["phishing (0)", "legitimate (1)"]
    ),
)
rf_preds = rf_model.predict(X_external)
rf_external_probs = rf_model.predict_proba(X_external)[:, 1]
rf_ext_auc = roc_auc_score(y_external, rf_external_probs)
print("\n========== RANDOM FOREST EXTERNAL EVALUATION ==========")
print("Accuracy Score:", accuracy_score(y_external, rf_preds))
print(f"ROC AUC Score:  {rf_ext_auc:.4f}")
print("Classification Report:\n", classification_report(y_external, rf_preds))
joblib.dump(rf_model, "rf_phishing_model.pkl")

# ========================================================
# 5. LINEAR SVM
# ========================================================
print("\n--- Training Linear SVM ---")
linear_svm = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LinearSVC(C=1.0, random_state=42, max_iter=2000))
])
svm_cv_scores = cross_val_score(
    linear_svm, X_train, y_train, cv=cv_5fold, scoring="accuracy"
)
print(
    f"Linear SVM 5-Fold CV Accuracy: {svm_cv_scores.mean():.4f} (±"
    f" {lr_cv_scores.std():.4f})"
)
linear_svm.fit(X_train, y_train)
svm_internal_preds = linear_svm.predict(X_test)
svm_scores = linear_svm.decision_function(X_test)
svm_auc = roc_auc_score(y_test, svm_scores)
print("\n========== LINEAR SVM INTERNAL EVALUATION ==========")
print("Accuracy Score:", accuracy_score(y_test, svm_internal_preds))
print("svm AUC Score:  ", svm_auc)
print("Confusion Matrix:\n", confusion_matrix(y_test, svm_internal_preds))
print(
    "Classification Report:\n",
    classification_report(
        y_test,
        svm_internal_preds,
        target_names=["phishing (0)", "legitimate (1)"],
    ),
)
svm_preds = linear_svm.predict(X_external)
svm_ext_scores = linear_svm.decision_function(X_external)
svm_ext_auc = roc_auc_score(y_external, svm_ext_scores)

print("SVM External Accuracy:", accuracy_score(y_external, svm_preds))
print(f"ROC AUC Score:  {svm_ext_auc:.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_external, svm_preds))
print(
    "Classification Report:\n",
    classification_report(
        y_external, svm_preds, target_names=["phishing (0)", "legitimate (1)"]
    ),
)
joblib.dump(linear_svm, "svm_phishing_model.pkl")

# ========================================================
# 6. XGBOOST EVALUATION
# ========================================================
print("\n--- Training XGBoost Classifier ---")
xgb_model = XGBClassifier(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)
xgb_cv_scores = cross_val_score(
    xgb_model, X_train, y_train, cv=cv_5fold, scoring="accuracy"
)
print(
    f"XGBoost 5-Fold CV Accuracy: {xgb_cv_scores.mean():.4f} (±"
    f" {xgb_cv_scores.std():.4f})"
)
xgb_model.fit(X_train, y_train)
xgb_internal_preds = rf_model.predict(X_test)
xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
xgb_auc = roc_auc_score(y_test, xgb_probs)
print("\n========== XGBOOST FOREST INTERNAL EVALUATION ==========")
print("Accuracy Score:", accuracy_score(y_test, xgb_internal_preds))
print(f"ROC AUC Score:  {xgb_auc:.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, xgb_internal_preds))
print(
    "Classification Report:\n",
    classification_report(
        y_test, xgb_internal_preds, target_names=["phishing (0)", "legitimate (1)"]
    ),
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
# Index 0 = Phishing Probability, Index 1 = Legitimate Probability
xgb_phishing_probs = xgb_model.predict_proba(X_external)[:, 0]
xgb_external_probs = xgb_model.predict_proba(X_external)[:, 1]
threshold = 0.25
t_preds = np.where(xgb_phishing_probs >= threshold, 0, 1)
thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90]
xgb_ext_probs = xgb_model.predict_proba(X_external)[:, 1]
xgb_ext_auc = roc_auc_score(y_external, xgb_ext_probs)
print("\n" + "=" * 80)
print("XGBOOST EXTERNAL VALIDATION - THRESHOLD TESTING")
print("=" * 80)

print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<12}"
)

results = []

for threshold in thresholds:

    # Phishing = 0
    # Legitimate = 1
    predictions = np.where(
        xgb_phishing_probs >= threshold,
        0,
        1
    )

    accuracy = accuracy_score(y_external, predictions)

    # For phishing class (0)
    precision = precision_score(
        y_external,
        predictions,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        y_external,
        predictions,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        y_external,
        predictions,
        pos_label=0,
        zero_division=0
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

    print(
        f"{threshold:<12.2f}"
        f"{accuracy:<12.4f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
    )
print("=" * 40)
print(f" XGBoost External Evaluation (Threshold = {threshold}) ")
print("=" * 40)
print(f"Accuracy Score: {accuracy_score(y_external, t_preds):.4f}")
print(f"ROC AUC Score: {xgb_ext_auc:.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_external, t_preds))
print("\nClassification Report:\n", classification_report(y_external, t_preds, target_names=['phishing (0)', 'legitimate (1)']))



# XGBoost probabilities
xgb_probs = xgb_model.predict_proba(X_test)[:, 0]

# Threshold = 0.25
xgb_preds = np.where(xgb_probs > 0.25, 0, 1)

# Confusion matrix
cm = confusion_matrix(y_test, xgb_preds)

# Heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Phishing (0)', 'Legitimate (1)'],
    yticklabels=['Phishing (0)', 'Legitimate (1)']
)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('XGBoost Confusion Matrix (Threshold = 0.25)')
plt.savefig('confusion_matrix.png')
joblib.dump(xgb_model, "xgb_phishing_model.pkl")
import json
lr_probs = lr_pipeline.predict_proba(X_test)[:, 1]
rf_probs = rf_model.predict_proba(X_test)[:, 1]
svm_scores = linear_svm.decision_function(X_test)
xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probs)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
fpr_svm, tpr_svm, _ = roc_curve(y_test, svm_scores)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_probs)

# 3. Plot ROC Curves
plt.figure(figsize=(10, 7), dpi=300)

plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {lr_auc:.4f})', linewidth=2)
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {rf_auc:.4f})', linewidth=2)
plt.plot(fpr_svm, tpr_svm, label=f'Linear SVM (AUC = {svm_auc:.4f})', linewidth=2)
plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {xgb_auc:.4f})', linewidth=2, linestyle='--')

# Plot Baseline (Random Classifier)
plt.plot([0, 1], [0, 1], color='navy', linestyle=':', label='Random Chance (AUC = 0.50)')

# Formatting & Styling
plt.title('ROC-AUC Curve Comparison - Phishing Detection Models', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=12)
plt.xlim([-0.01, 1.0])
plt.ylim([0.0, 1.05])
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='lower right', fontsize=11, frameon=True)

plt.tight_layout()
plt.savefig('roc_auc_comparison.png')


print("Saved roc_auc_comparison.png successfully!")

model_metrics = {
    "accuracy": round(float(accuracy_score(y_test, xgb_internal_preds)) * 100, 2),
    "roc_auc": round(float(xgb_auc), 4),
    "precision": round(float(precision_score(y_test, xgb_internal_preds, pos_label=0)) * 100, 2),
    "recall": round(float(recall_score(y_test, xgb_internal_preds, pos_label=0)) * 100, 2),
    "f1_score": round(float(f1_score(y_test, xgb_internal_preds, pos_label=0)) * 100, 2),
    "confusion_matrix": {
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1])
    }
}

# Save metrics artifact
with open("model_metrics.json", "w") as f:
    json.dump(model_metrics, f, indent=4)

print("Saved model_metrics.json successfully!")
# ========================================================
#
# ========================================================
# 7. NEURAL NETWORK (TENSORFLOW) 5-FOLD CV & FIT
# ========================================================
print("\n--- Evaluating Neural Network with 5-Fold CV ---")


def build_nn(input_shape):
  model = Sequential([
      Input(shape=(input_shape,)),
      Dense(64, activation="relu"),
      Dropout(0.3),
      Dense(32, activation="relu"),
      Dropout(0.3),
      Dense(1, activation="sigmoid"),
  ])

  model.compile(
      optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
  )

  return model


# ========================================================
# 5-FOLD CROSS-VALIDATION
# ========================================================
nn_cv_scores = []

for fold, (train_idx, val_idx) in enumerate(cv_5fold.split(X_train, y_train)):
  X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
  X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

  fold_scaler = StandardScaler()

  X_tr_scaled = fold_scaler.fit_transform(X_tr)
  X_va_scaled = fold_scaler.transform(X_va)

  fold_nn = build_nn(X_tr_scaled.shape[1])

  es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

  fold_nn.fit(
      X_tr_scaled,
      y_tr,
      epochs=50,
      batch_size=32,
      validation_data=(X_va_scaled, y_va),
      callbacks=[es],
      verbose=0,
  )

  val_preds = (fold_nn.predict(X_va_scaled, verbose=0) >= 0.5).astype(int)

  score = accuracy_score(y_va, val_preds)
  nn_cv_scores.append(score)

print(
    f"Neural Network 5-Fold CV Accuracy: {np.mean(nn_cv_scores):.4f} (±"
    f" {np.std(nn_cv_scores):.4f})"
)
# Predict class probabilities for the external dataset
nn_ext_probs = fold_nn.predict(X_external).ravel()

# Convert probabilities to binary predictions (using standard 0.5 threshold)
nn_preds = np.where(nn_ext_probs >= 0.5, 1, 0)

# Calculate ROC-AUC score
nn_ext_auc = roc_auc_score(y_external, nn_ext_probs)
# ========================================================
# FINAL NEURAL NETWORK FIT
# ========================================================
print("\n--- Training Final Neural Network Model ---")

# Split the original training set into:
# 80% final NN training data
# 20% NN validation data
X_nn_train, X_nn_val, y_nn_train, y_nn_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# Fit scaler ONLY on the NN training data
nn_scaler = StandardScaler()

X_nn_train_scaled = nn_scaler.fit_transform(X_nn_train)
X_nn_val_scaled = nn_scaler.transform(X_nn_val)

# Transform internal test and external validation data
X_test_scaled = nn_scaler.transform(X_test)
X_external_scaled = nn_scaler.transform(X_external)

# Save the scaler for use in the Flask application
joblib.dump(nn_scaler, "nn_scaler.pkl")

# Build final neural network
nn_model = build_nn(X_nn_train_scaled.shape[1])

early_stopping = EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

# Train using the explicitly separated validation set
nn_model.fit(
    X_nn_train_scaled,
    y_nn_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_nn_val_scaled, y_nn_val),
    callbacks=[early_stopping],
    verbose=0,
)

# ========================================================
# Neural Network Internal Evaluation
# ========================================================
nn_int_probs = nn_model.predict(X_test_scaled, verbose=0).flatten()

# Default threshold = 0.5
nn_int_preds = (nn_int_probs >= 0.5).astype(int)

print("\n========== NEURAL NETWORK INTERNAL EVALUATION ==========")
print("Accuracy Score:", accuracy_score(y_test, nn_int_preds))
print(
    "Classification Report:\n",
    classification_report(
        y_test, nn_int_preds, target_names=["phishing (0)", "legitimate (1)"]
    ),
)
print("Confusion Matrix:\n", confusion_matrix(y_test, nn_int_preds))

# ========================================================
# Neural Network External Evaluation
# ========================================================
nn_ext_probs = nn_model.predict(X_external_scaled, verbose=0).flatten()

# Default threshold = 0.5
nn_ext_preds = (nn_ext_probs >= 0.5).astype(int)

print("\n========== NEURAL NETWORK EXTERNAL EVALUATION ==========")
print("Accuracy Score:", accuracy_score(y_external, nn_ext_preds))
print(
    "Classification Report:\n",
    classification_report(
        y_external,
        nn_ext_preds,
        target_names=["phishing (0)", "legitimate (1)"],
    ),
)
print("Confusion Matrix:\n", confusion_matrix(y_external, nn_ext_preds))

# Save final neural network
nn_model.save("phishing_neural_network.keras")
print("\nAll models and artifacts trained and saved successfully!")

import shap
import matplotlib.pyplot as plt

print("\n--- Generating SHAP Explanations for XGBoost ---")

# 1. Create TreeExplainer
explainer = shap.TreeExplainer(xgb_model)

# 2. Compute SHAP values on a sample of test data (e.g., 500 rows for speed)
X_sample = X_test.sample(min(500, len(X_test)), random_state=42)
shap_values = explainer(X_sample)

# 3. Save Summary Plot (Bar Chart of Feature Importance)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
plt.title("Top Feature Importances (SHAP)", fontsize=14)
plt.tight_layout()
plt.savefig("shap_summary_bar.png", dpi=300)
plt.close()
# 4. Save Detailed Impact Plot (Beeswarm plot)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_sample, show=False)
plt.title("SHAP Feature Impact on Model Predictions", fontsize=14)
plt.tight_layout()
plt.savefig("shap_summary_beeswarm.png", dpi=300)
plt.close()

print("SHAP plots saved as 'shap_summary_bar.png' and 'shap_summary_beeswarm.png'!")
# 1. Generate probabilities/scores on the external dataset
lr_ext_probs = lr_pipeline.predict_proba(X_external)[:, 1]
rf_ext_probs = rf_model.predict_proba(X_external)[:, 1]
svm_ext_scores = linear_svm.decision_function(X_external)
xgb_ext_probs = xgb_model.predict_proba(X_external)[:, 1]
nn_ext_probs = fold_nn.predict(X_external_scaled).ravel()

# 2. Compute ROC curves using y_external
fpr_lr_ex, tpr_lr_ex, _ = roc_curve(y_external, lr_ext_probs)
fpr_rf_ex, tpr_rf_ex, _ = roc_curve(y_external, rf_ext_probs)
fpr_svm_ex, tpr_svm_ex, _ = roc_curve(y_external, svm_ext_scores)
fpr_xgb_ex, tpr_xgb_ex, _ = roc_curve(y_external, xgb_ext_probs)
fpr_nn_ex, tpr_nn_ex, _ = roc_curve(y_external, nn_ext_probs)

# 3. Calculate AUC Scores
lr_ext_auc = roc_auc_score(y_external, lr_ext_probs)
rf_ext_auc = roc_auc_score(y_external, rf_ext_probs)
svm_ext_auc = roc_auc_score(y_external, svm_ext_scores)
xgb_ext_auc = roc_auc_score(y_external, xgb_ext_probs)
nn_ext_auc = roc_auc_score(y_external, nn_ext_probs)

# 4. Plot ROC Curves
plt.figure(figsize=(10, 7), dpi=300)

plt.plot(fpr_lr_ex, tpr_lr_ex, label=f'Logistic Regression (AUC = {lr_ext_auc:.4f})', linewidth=2)
plt.plot(fpr_rf_ex, tpr_rf_ex, label=f'Random Forest (AUC = {rf_ext_auc:.4f})', linewidth=2)
plt.plot(fpr_svm_ex, tpr_svm_ex, label=f'Linear SVM (AUC = {svm_ext_auc:.4f})', linewidth=2)
plt.plot(fpr_xgb_ex, tpr_xgb_ex, label=f'XGBoost (AUC = {xgb_ext_auc:.4f})', linewidth=2, linestyle='--')
plt.plot(fpr_nn_ex, tpr_nn_ex, label=f'Neural Network (AUC = {nn_ext_auc:.4f})', linewidth=2)

# Plot Baseline (Random Classifier)
plt.plot([0, 1], [0, 1], color='navy', linestyle=':', label='Random Chance (AUC = 0.50)')

# Formatting & Styling
plt.title('ROC-AUC Curve Comparison - External Validation', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=12)
plt.xlim([-0.01, 1.0])
plt.ylim([0.0, 1.05])
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='lower right', fontsize=11, frameon=True)

plt.tight_layout()
plt.savefig('roc_auc_ext_comparison.png')
plt.show()

