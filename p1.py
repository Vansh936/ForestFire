import pickle
import numpy as nm
import pandas as pd
from sklearn.preprocessing import StandardScaler
from flask import Flask,request,jsonify,render_template

application=Flask(__name__)
app=application

#Importing ridge regressor and standerd scaler pickle
ridge_model = pickle.load(open("Models\\ridge.pkl", "rb"))
scaler_model=pickle.load(open("Models\\scaler.pkl",'rb'))

@app.route("/")
def index():
    return render_template('index.html')

@app.route("/predictdata",methods=['GET','POST'])
def predict_datapoints():
    if request.method=='POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))

        scaled_data=scaler_model.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes]])
        result=ridge_model.predict(scaled_data)
        return render_template('home.html',prediction_text=f"🔥 Predicted Fire Index: {round(result[0], 2)}")
        
    else:
        return render_template('home.html')

if __name__=="__main__":
    app.run(host="0.0.0.0")