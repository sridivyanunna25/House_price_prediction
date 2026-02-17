import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from load_data import load_data

# Load model and data
model = joblib.load("models/house_price_model.pkl")
df = load_data()

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# Predict
y_pred = model.predict(X)

print("MAE:", mean_absolute_error(y, y_pred))
print("MSE:", mean_squared_error(y, y_pred))
print("R2 Score:", r2_score(y, y_pred))
