import joblib
import pandas as pd

from preprocess import load_data,clean_data
from train import prepare_features

def load_model(filepath="model/bike_model.pkl"):
    model=joblib.load(filepath)
    return model

def predict_single(model, raw_df, from_app=False):
    if from_app:
        X, _ = prepare_features(raw_df)
    else:
        df_clean = clean_data(raw_df)
        X, _ = prepare_features(df_clean)
    prediction = model.predict(X)
    return prediction

if __name__ == "__main__":
    raw_df = load_data("data/Dataset.csv")
    model = load_model()
    predictions = predict_single(model, raw_df)
    print(predictions[:5])
