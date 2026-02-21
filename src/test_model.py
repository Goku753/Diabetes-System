import joblib
import numpy as np

model = joblib.load("models/diabetes_model.joblib")

# Sample input (Diabetic case)
test_data = np.array([[6, 165, 88, 35, 180, 34.2, 0.85, 45]])

prediction = model.predict(test_data)

if prediction[0] == 1:
    print("Prediction: Diabetic")
else:
    print("Prediction: Non-Diabetic")
