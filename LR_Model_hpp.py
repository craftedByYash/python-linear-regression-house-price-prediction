# ============================================================
# HOUSE PRICE PREDICTION
# TRAIN MODEL
# ============================================================

# ==========================
# STEP 1 : Import Libraries
# ==========================

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================
# STEP 2 : Load Dataset
# ==========================

df = pd.read_csv("House Price India.csv")

print("Dataset Loaded Successfully\n")

print(df.head())

print("\nShape :", df.shape)

print("\nColumns")

print(df.columns)


# ==========================
# STEP 3 : Missing Values
# ==========================

print("\nMissing Values")

print(df.isnull().sum())


# ==========================
# STEP 4 : Duplicate Values
# ==========================

print("\nDuplicate Rows :", df.duplicated().sum())

df = df.drop_duplicates()


# ==========================
# STEP 5 : Features & Target
# ==========================

X = df.drop("Price", axis=1)

y = df["Price"]


# ==========================
# STEP 6 : Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42

)


print("\nTrain Shape :", X_train.shape)

print("Test Shape :", X_test.shape)


# ==========================
# STEP 7 : Feature Scaling
# ==========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)


print("\nScaling Completed")


# ==========================
# STEP 8 : Train Model
# ==========================

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Trained Successfully")


# ==========================
# STEP 9 : Prediction
# ==========================

y_pred = model.predict(X_test)


# ==========================
# STEP 10 : Evaluation
# ==========================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


print("\n========== Model Performance ==========")

print("MAE :", mae)

print("MSE :", mse)

print("RMSE :", rmse)

print("R2 Score :", r2)


# ==========================
# STEP 11 : Actual vs Prediction
# ==========================

results = pd.DataFrame({

    "Actual Price": y_test.values,

    "Predicted Price": y_pred

})

print(results.head())


# ==========================
# STEP 12 : Save Model
# ==========================

with open("house_price_model.pkl","wb") as file:

    pickle.dump(model,file)

print("\nModel Saved Successfully")


# ==========================
# STEP 13 : Save Scaler
# ==========================

with open("scaler.pkl","wb") as file:

    pickle.dump(scaler,file)

print("Scaler Saved Successfully")