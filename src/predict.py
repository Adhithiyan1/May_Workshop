import joblib

LR=joblib.load("src/linear_regression.pkl")

print("Model Loaded")

print(LR.predict([[-0.33566218 , 0.30325653]]))