from flask import Flask, request, jsonify
from sklearn.linear_model import LinearRegression
import numpy as np

app = Flask(__name__)

X_train = np.array([[1], [2], [3], [4], [5]], dtype=float)
y_train = np.array([2, 4, 6, 8, 10], dtype=float)


model = LinearRegression()
model.fit(X_train, y_train)

@app.route("/predict-regression", methods=["POST"])
def predict_regression():
    data = request.get_json(silent=True) or {}
    x = data.get("x")

    if x is None:
        return jsonify({"error": "Le champ 'x' est requis"}), 400

    try:
        x_value = float(x)
        prediction = model.predict(np.array([[x_value]]))[0]

        return jsonify({
            "input": x_value,
            "prediction": float(prediction)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400
