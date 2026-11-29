from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load(r"C:\Users\Mvedangini\Downloads\Data\home_loan_model.pkl")
model_cols = joblib.load(r"C:\Users\Mvedangini\Downloads\Data\model_columns.pkl")

@app.route('/predict', methods=['POST'])
def predict():
    df = pd.DataFrame([request.json]).reindex(columns=model_cols, fill_value=0)
    prob = float(model.predict_proba(df)[0][1])
    return jsonify({
        "default_probability": round(prob, 4),
        "risk_decision": "High Risk (Reject)" if prob > 0.5 else "Low Risk (Approve)"
    })

if __name__ == '__main__':
    app.run(port=5000)
