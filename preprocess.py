import pandas as pd 
import numpy as np

def load_data(file_path):
    df=pd.read_csv(file_path)
    return df

def clean_data(df):
    # replace ? with nan
    df= df.replace("?",np.nan)

    # convert date column
    df["dteday"] = pd.to_datetime(df["dteday"], format="%d-%m-%Y")

    # convert num col that came in as string 
    num_col=["temp", "atemp", "hum", "windspeed", "casual", "registered"]
    for col in num_col:
        df[col]=pd.to_numeric(df[col],errors="coerce")
    
    # fill catagorical null values with mode
    cat_col=["season", "yr", "mnth", "holiday", "workingday", "weathersit"]
    for col in cat_col:
        df[col] = df[col].fillna(df[col].mode()[0])
    
    # fill numeric col with mean 
    for col in num_col:
        df[col] = df[col].fillna(df[col].median())        
    return df


if __name__ == "__main__":
    df_raw = load_data("data/Dataset.csv")
    df_clean = clean_data(df_raw)
    print(df_clean.shape)
    print(df_clean.head())