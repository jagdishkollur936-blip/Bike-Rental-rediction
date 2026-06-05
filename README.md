# Bike Demand Predictor

A machine learning web app that predicts hourly bike rental demand based on weather and time conditions.

---

## What It Does

Users input conditions like hour of the day, temperature, wind speed, and weather — and the app instantly predicts how many bikes are likely to be rented.

Built as a fully structured ML pipeline with a Streamlit interface.

---

## Tech Stack

- Python
- LightGBM
- Streamlit
- Pandas, Scikit-learn
- Joblib

---

## How to Run Locally

1. Clone the repository
git clone https://github.com/jagdishkollur/bike-demand-project.git
cd bike-demand-project
2. Install dependencies
pip install -r requirements.txt
3. Train the model
python train.py
4. Launch the app
streamlit run app.py
## Project Structure
bike-demand-project/
├── data/
├── model/
├── preprocess.py
├── train.py
├── predict.py
├── app.py
└── requirements.txt
---

## Author

Jagdish | Data Science | Bengaluru
