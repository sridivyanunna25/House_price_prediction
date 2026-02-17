import joblib
import numpy as np

model = joblib.load("models/house_price_model.pkl")

sample_house = np.array([[
    8.3252,  # MedInc
    41,      # HouseAge
    6.984,   # AveRooms
    1.023,   # AveBedrms
    322,     # Population
    2.555,   # AveOccup
    37.88,   # Latitude
    -122.23  # Longitude
]])

prediction = model.predict(sample_house)

print(f"🏠 Predicted Median House Value: ${prediction[0] * 100000:,.2f}")
