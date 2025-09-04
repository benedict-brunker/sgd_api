# main.py 

from fastapi import FastAPI 
from starlette.responses import JSONResponse 
import joblib
import pandas as pd
import os 
import sys

app = FastAPI() 

# load your trained model from models folder and save it into a variabled called sgd_pipe 
app_dir = os.path.dirname(os.path.abspath(__file__)) 
project_dir = os.path.dirname(app_dir)
models_dir = os.path.join(project_dir, "models") 

# -- Debug block for path definitions  -- # 
# print("Directory where script located: ", app_dir) 
# print("Project (parent) directory: ", project_dir) 
# print("Models dir: ", models_dir) 
# sys.exit() 

with open(os.path.join(models_dir, "sgd_pipe.joblib"), 'rb') as f: 
    sgd_pipe = joblib.load(f)

"""
Inside the main.py file, create a function called read_root() that will return a dictionary with Hello as key and World as value. 
Add a decorator to it in order to add a GET endpoint to app on the root. 
""" 
@app.get("/") 
def read_root(): 
    return {"Hello": "World"}


@app.get("/health", status_code=200)
def healthcheck(): 
    return "SGDClassifier is all ready to go!"  

# function that specifies datatypes for features and returns them as a dictionary keyed by their names
def format_features(
       General_Health: str, 
       Checkup: str, 
       Exercise: str, 
       Skin_Cancer: str, 
       Other_Cancer: str, 
       Depression: str, 
       Diabetes: str, 
       Arthritis: str, 
       Sex: str, 
       Age_Category: str, 
       Height_cm: float,  # exact original field name is 'Height_(cm)' 
       Weight_kg: float,  # exact original field name is 'Weight_(kg)' 
       BMI: float, 
       Smoking_History: str, 
       Alcohol_Consumption: float, 
       Fruit_Consumption: float, 
       Green_Vegetables_Consumption: float, 
       FriedPotato_Consumption: float 
):
    return {
        'General_Health': [General_Health],
        'Checkup': [Checkup],
        'Exercise': [Exercise],
        'Skin_Cancer': [Skin_Cancer],
        'Other_Cancer': [Other_Cancer],
        'Depression': [Depression],
        'Diabetes': [Diabetes],
        'Arthritis': [Arthritis],
        'Sex': [Sex],
        'Age_Category': [Age_Category],
        'Height_cm': [Height_cm],
        'Weight_kg': [Weight_kg],
        'BMI': [BMI],
        'Smoking_History': [Smoking_History],
        'Alcohol_Consumption': [Alcohol_Consumption],
        'Fruit_Consumption': [Fruit_Consumption],
        'Green_Vegetables_Consumption': [Green_Vegetables_Consumption],
        'FriedPotato_Consumption': [FriedPotato_Consumption] 
    }


@app.get("/cvd/risks/prediction")
def predict(
        general_health, 
        checkup, 
        exercise,
        skin_cancer,
        other_cancer, 
        depression,
        diabetes,
        arthritis, 
        sex, 
        age_category, 
        height, 
        weight, 
        bmi, 
        smoking_history,
        alcohol_consumption, 
        fruit_consumption, 
        green_vegetables_consumption, 
        friedpotato_consumption 
): 
    features_dict = format_features(
        general_health,
        checkup,
        exercise,
        skin_cancer,
        other_cancer, 
        depression, 
        diabetes,
        arthritis, 
        sex, 
        age_category,
        height,
        weight,
        bmi,
        smoking_history,
        alcohol_consumption,
        fruit_consumption,
        green_vegetables_consumption,
        friedpotato_consumption
    ) 
    X = pd.DataFrame(features_dict) 
    sgd_pipe.fit(X) 
    preds = sgd_pipe.predict(X) 

    return JSONResponse(preds.tolist()) 
