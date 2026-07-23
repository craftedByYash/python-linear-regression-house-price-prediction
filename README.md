# 🏠 House Price Prediction using Linear Regression (Scikit-learn)

A Machine Learning project that predicts house prices using **Linear Regression** in Python with **Scikit-learn**. The project covers the complete ML workflow including data preprocessing, feature scaling, model training, evaluation, model saving, model loading, and prediction.

---

# 🚀 Features

- Linear Regression using Scikit-learn
- Data preprocessing
- Missing value checking
- Duplicate row removal
- Train/Test Split
- Feature Scaling
- Model Evaluation
- Save trained model
- Load saved model
- Predict house prices from user input

---

# 📂 Project Structure

```
Project/
│
├── LR_Model_hpp.py          # Train the model
├── Load_Model.py            # Load saved model & predict
├── house_price_model.pkl    # Saved model
├── scaler.pkl               # Saved scaler
├── House Price India.csv    # Dataset
├── README.md
```

---

# 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Pickle

---

# 📊 Workflow

1. Load Dataset
2. Handle Missing Values
3. Remove Duplicate Records
4. Select Features & Target
5. Split Training and Testing Data
6. Feature Scaling
7. Train Linear Regression Model
8. Evaluate Performance
9. Save Model
10. Load Model
11. Predict House Prices

---

# 📈 Evaluation Metrics

The model is evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

---

# 💾 Model Saving

After training, the following files are generated:

- `house_price_model.pkl`
- `scaler.pkl`

These files allow predictions without retraining the model.

---

# ▶️ How to Run

## Install Dependencies

```bash
pip install pandas numpy scikit-learn
```

## Train Model

```bash
python LR_Model_hpp.py
```

## Predict Using Saved Model

```bash
python Load_Model.py
```

---

# 📥 Sample Input

```
Area : 2500
Bedrooms : 4
Bathrooms : 3
Age : 10
```

## Sample Output

```
Predicted House Price

₹ 14,250,000
```

---

# 📚 Dataset

The project uses a house price dataset containing various property features such as:

- Area
- Bedrooms
- Bathrooms
- Floors
- Parking
- Age
- Price

---

# 📦 Libraries Used

- pandas
- numpy
- scikit-learn
- pickle

---

# 🎯 Learning Outcomes

This project demonstrates:

- Data Preprocessing
- Feature Scaling
- Linear Regression
- Model Evaluation
- Model Serialization
- Machine Learning Pipeline

---

# ⭐ Future Improvements

- Polynomial Regression
- Ridge Regression
- Lasso Regression
- Cross Validation
- Hyperparameter Tuning
- Flask/FastAPI Deployment
- Streamlit Web App

---

# 👨‍💻 Author

**Yashraj Darade**

GitHub: https://github.com/craftedByYash

---

# 📄 License

MIT License

Feel free to use, modify, and improve this project.

---

⭐ If you found this project useful, don't forget to Star the repository.
