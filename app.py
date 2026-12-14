# Flask web application that uses the trained fruit classifier.
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the saved model and its test accuracy once, before the server starts.
saved = joblib.load("model/model.joblib")
model = saved["model"]
accuracy = saved["accuracy"]


@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    error = ""
    entered = None

    if request.method == "POST":
        try:
            sweetness = float(request.form.get("sweetness", ""))
            sourness = float(request.form.get("sourness", ""))
            weight = float(request.form.get("weight_g", ""))

            if not (0 <= sweetness <= 10):
                error = "Sweetness must be between 0 and 10."
            elif not (0 <= sourness <= 10):
                error = "Sourness must be between 0 and 10."
            elif not (50 <= weight <= 300):
                error = "Weight must be between 50 and 300 g."
            else:
                fruit = pd.DataFrame({
                    "sweetness": [sweetness],
                    "sourness": [sourness],
                    "weight_g": [weight],
                })
                result = model.predict(fruit)[0]
                entered = {
                    "sweetness": sweetness,
                    "sourness": sourness,
                    "weight": weight,
                }
        except ValueError:
            error = "Enter valid numbers."

    return render_template("index.html", result=result, error=error,
                           entered=entered, accuracy=accuracy)


if __name__ == "__main__":
    app.run()
