#necessary libraries: pandas, numpy, scikit-learn and joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

#Defines exactly which 5 columns I'll use, so I don't crash my computer loading all of them
cols = ["loan_amnt", "int_rate", "annual_inc", "dti", "loan_status"]
#Reads the specified csv files using pandas, applying the column filter, and dropping any rows with missing data 
df = pd.read_csv("data/loan_data_2007_2014.csv", usecols=cols).dropna()



#Filters the data to only include loans that are completely finished (either fully paid or charged off)
df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])]

#creates a new column named "target". if loan_status is "charged off", it assigns a 1 otherwise it assigns a 0
df["target"] = np.where(df["loan_status"] == 'Charged Off', 1, 0)

#X contains the financial features (we drop the answers so the model can't cheat)
X = df.drop(columns=["loan_status","target"])

#Y contains only the answers (the 1s an 0s)
y = df["target"]

#splits the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Initializes the machine learning model. Think of n_estimators=50 as 50 independent "decision trees"voting on the outcome.
model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)

#The most important line: this commands the model to actually look at the training data and learn patterns.
model.fit(X_train, y_train)

#exports model to light weight file to prepare for frontend
joblib.dump(model, "credit_model.pkl")
