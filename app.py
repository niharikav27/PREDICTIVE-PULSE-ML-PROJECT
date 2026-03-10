from flask import Flask, render_template, request
import joblib
import numpy as np

# load model
model = joblib.load("heart_disease_model.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    age = int(request.form["age"])
    gender = int(request.form["gender"])
    height = int(request.form["height"])
    weight = int(request.form["weight"])
    ap_hi = int(request.form["ap_hi"])
    ap_lo = int(request.form["ap_lo"])
    cholesterol = int(request.form["cholesterol"])
    gluc = int(request.form["gluc"])
    smoke = int(request.form["smoke"])
    alco = int(request.form["alco"])
    active = int(request.form["active"])

    features = np.array([[age, gender, height, weight, ap_hi, ap_lo,
                          cholesterol, gluc, smoke, alco, active]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "High Risk of Heart Disease"
    else:
        result = "Low Risk of Heart Disease"

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)