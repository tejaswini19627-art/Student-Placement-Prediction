
from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)

# Load the saved Logistic Regression model and preprocessor
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "best_model.pkl")
preprocessor = joblib.load(BASE_DIR / "preprocessor.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        # Convert percentage values into numbers
        numeric_columns = [
            "ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"
        ]

        for column in numeric_columns:
            data[column] = float(data[column])

            if not 0 <= data[column] <= 100:
                return jsonify({
                    "error": f"{column} must be between 0 and 100."
                }), 400

        # Prepare student data in the correct column order
        student = pd.DataFrame([{
            "gender": data["gender"],
            "ssc_p": data["ssc_p"],
            "ssc_b": data["ssc_b"],
            "hsc_p": data["hsc_p"],
            "hsc_b": data["hsc_b"],
            "hsc_s": data["hsc_s"],
            "degree_p": data["degree_p"],
            "degree_t": data["degree_t"],
            "workex": data["workex"],
            "etest_p": data["etest_p"],
            "specialisation": data["specialisation"],
            "mba_p": data["mba_p"]
        }])

        # Apply the saved preprocessing
        processed_student = preprocessor.transform(student)

        # Predict using Logistic Regression
        prediction = int(model.predict(processed_student)[0])

        if prediction == 1:
            result = "Placed"
            message = "Student is likely to get PLACED!"
        else:
            result = "Not Placed"
            message = "Student is likely to be NOT PLACED."

        return jsonify({
            "prediction": prediction,
            "result": result,
            "message": message
        })

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 400


if __name__ == "__main__":
    app.run(debug=True)
