# ============================================================
# HOUSE PRICE PREDICTION
# LOAD MODEL
# ============================================================

# ==========================
# STEP 1 : Import Libraries
# ==========================

import pandas as pd
import pickle


# ==========================
# STEP 2 : Load Dataset
# ==========================

df = pd.read_csv("House Price India.csv")


# ==========================
# STEP 3 : Load Model
# ==========================

with open("house_price_model.pkl","rb") as file:

    model = pickle.load(file)

print("Model Loaded Successfully")


# ==========================
# STEP 4 : Load Scaler
# ==========================

with open("scaler.pkl","rb") as file:

    scaler = pickle.load(file)

print("Scaler Loaded Successfully")


# ==========================
# STEP 5 : Take Sample House
# ==========================

sample_house = df.drop("Price",axis=1).iloc[0].copy()


# ==========================
# STEP 6 : User Input
# ==========================

print("\n========= HOUSE PRICE PREDICTION =========")


sample_house["number of bedrooms"] = int(input("Enter Bedrooms : "))

sample_house["number of bathrooms"] = float(input("Enter Bathrooms : "))

sample_house["living area"] = float(input("Enter Living Area : "))

sample_house["Built Year"] = int(input("Enter Built Year : "))


# ==========================
# STEP 7 : Convert DataFrame
# ==========================

sample_house = pd.DataFrame([sample_house])


# ==========================
# STEP 8 : Apply Scaler
# ==========================

sample_house = scaler.transform(sample_house)


# ==========================
# STEP 9 : Prediction
# ==========================

prediction = model.predict(sample_house)


# ==========================
# STEP 10 : Result
# ==========================

print("\n===================================")

print("Predicted House Price")

print("₹{:,.2f}".format(prediction[0]))

print("===================================")