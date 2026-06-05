import joblib
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import load_data, clean_data

def prepare_features(df):
    cols_to_drop = ["casual", "registered", "instant",
                    "dteday", "yr", "mnth",
                    "weekday", "hum", "temp", "season"]
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    df["holiday"] = (df["holiday"] == "Yes").astype(int)
    df["workingday"] = (df["workingday"] == "Working Day").astype(int)
    df = pd.get_dummies(df, columns=["weathersit"], drop_first=True)
    
    weather_cols = [c for c in df.columns if "weathersit" in c
                    and ("Mist" in c or "Snow" in c or "Light" in c)]
    if weather_cols:
        df["bad_weather"] = df[weather_cols].max(axis=1)
    else:
        df["bad_weather"] = 0

    # Ensure all expected columns exist
    expected_cols = ["hr", "holiday", "workingday", "atemp", "windspeed",
                     "weathersit_Heavy Rain", "weathersit_Light Snow",
                     "weathersit_Mist", "bad_weather"]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0

    df = df[expected_cols]

    X = df.drop("cnt", axis=1) if "cnt" in df.columns else df
    y = df["cnt"] if "cnt" in df.columns else None
    return X, y

def train_model(X_train, y_train):
    pipeline = Pipeline(steps=[
        ("scaler", StandardScaler().set_output(transform="pandas")),
        ("model", LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            random_state=42
        ))
    ])
    pipeline.fit(X_train, y_train)
    return pipeline

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print("MAE :", round(mean_absolute_error(y_test, y_pred), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
    print("R2  :", round(r2_score(y_test, y_pred), 4))

def save_model(model, filepath="model/bike_model.pkl"):
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")

if __name__ == "__main__":
    df_raw = load_data("data/Dataset.csv")
    df_clean = clean_data(df_raw)
    X, y = prepare_features(df_clean)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    save_model(model)