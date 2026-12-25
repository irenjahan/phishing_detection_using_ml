from flask import Flask, render_template, request
import json
import joblib
import pandas as pd
import shap
from flask import Flask, render_template, request

from explanation import generate_shap_explanations
from feature_extractor import extract_features

app = Flask(__name__)

# Load saved assets
model = joblib.load("xgb_phishing_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")
explainer = shap.TreeExplainer(model)

PHISHING_THRESHOLD = 0.25


def get_top_shap_features(input_df, prediction, max_n=5):
    shap_values = explainer.shap_values(input_df)[0]

    feature_impacts = []
    for col, s_val, f_val in zip(feature_columns, shap_values, input_df.iloc[0]):
        feature_impacts.append({
            'feature_name': col,
            'shap_value': float(s_val),
            'feature_value': float(f_val)
        })

    if prediction == "Legitimate":
        # Strictly keep features pushing TOWARD legitimate (> 0)
        filtered = [f for f in feature_impacts if f['shap_value'] > 0]
        # Sort highest positive impact first
        filtered.sort(key=lambda x: x['shap_value'], reverse=True)
    else:
        # Strictly keep features pushing TOWARD phishing (< 0)
        filtered = [f for f in feature_impacts if f['shap_value'] < 0]
        # Sort most negative impact first
        filtered.sort(key=lambda x: x['shap_value'])

    # Return up to max_n valid reasons (e.g., 2, 3, or 5 depending on what exists)
    return filtered[:max_n]

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    # Pass prediction to strictly get matching drivers (up to 5)
    if request.method == "POST":
        url = request.form.get("url", "").strip()

        if url:
            features = extract_features(url)
            input_data = pd.DataFrame([features]).reindex(columns=feature_columns, fill_value=0)

            # Calculate predictions
            probabilities = model.predict_proba(input_data)[0]

            # Adjust index matching according to your model classes
            phishing_prob = float(probabilities[0])
            legitimate_prob = float(probabilities[1])

            if phishing_prob >= PHISHING_THRESHOLD:
                prediction = "Phishing"
                confidence = phishing_prob * 100
            else:
                prediction = "Legitimate"
                confidence = legitimate_prob * 100

            # SHAP calculations (Guaranteed top 5)
            top_shap = get_top_shap_features(input_data, prediction=prediction, max_n=5)
            readable_reasons = generate_shap_explanations(top_shap)


            result = {
                "url": url,
                "prediction": prediction,
                "confidence": round(confidence, 2),
                "phishing_probability": round(phishing_prob * 100, 2),
                "legitimate_probability": round(legitimate_prob * 100, 2),
                "explanation": readable_reasons,
                "top_features": top_shap
            }

    return render_template("index.html", result=result)


try:
    with open("model_metrics.json", "r") as f:
        metrics_data = json.load(f)
except FileNotFoundError:
    metrics_data = None


@app.route("/performance")
def performance():
    return render_template("performance.html", metrics=metrics_data)


if __name__ == "__main__":
    app.run(debug=True)