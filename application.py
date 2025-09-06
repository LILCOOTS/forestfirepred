from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load the model and scaler
model = pickle.load(open("models/model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))


application = Flask(__name__)
app = application

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        Temp = request.form.get("temperature")
        RH = request.form.get("rh")
        Ws = request.form.get("ws")
        Rain = request.form.get("rain")
        FFMC = request.form.get("ffmc")
        DMC = request.form.get("dmc")
        ISI = request.form.get("isi")
        Classes = request.form.get("classes")
        Region = request.form.get("region")
        
        X = pd.DataFrame([[Temp, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]], columns=["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "ISI", "Classes", "Region"])

        X[["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "ISI", "Classes", "Region"]] = scaler.transform(X[["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "ISI", "Classes", "Region"]])
        prediction = model.predict(X)
        output = round(prediction[0], 2)
        return render_template("home.html", result=output)

    else:
        return render_template("home.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0")