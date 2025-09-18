from flask import Flask, request, jsonify
import joblib
import numpy as np

# Load saved model and scaler
model = joblib.load("iris_model.joblib")
scaler = joblib.load("scaler.joblib")
iris_species = ["setosa", "versicolor", "virginica"]

# Create Flask app
app = Flask(__name__)

@app.route("/")
def home():
    return "Iris Flower Prediction API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json  # expects JSON input: {"features":[5.1,3.5,1.4,0.2]}
    features = np.array(data["features"]).reshape(1, -1)
    features = scaler.transform(features)
    prediction = model.predict(features)[0]
    return jsonify({"prediction": iris_species[prediction]})

if __name__ == "__main__":
    app.run(debug=True)
