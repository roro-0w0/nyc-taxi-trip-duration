# 🚕 NYC Taxi Trip Duration Prediction

Predicting how long a New York City taxi trip will take, from raw records to a small web app. The selected model, **LightGBM**, reaches a test **R² of 0.810** (log scale) and a mean absolute error of **179 seconds**.

## Highlights

- Cleaned 60,000 raw trips down to 59,178 (1.37% removed)
- Built 24 features (12 base + 12 engineered)
- Compared six model families, from Linear Regression to gradient boosting
- Removed leaking columns (such as speed and dropoff time) before modelling
- Includes a Gradio web demo

## Pipeline

```mermaid
flowchart LR
    A[Raw data] --> B[Cleaning] --> C[EDA] --> D[Feature engineering] --> E[Modelling] --> F[Gradio app]
```

## Dataset

`NYC_Taxi_Trip_Duration_60000.csv`: 60,000 trips and 11 columns, including pickup time, coordinates, passenger count and vendor. The target is `trip_duration` in seconds, modelled as `log1p(trip_duration)`.

**Cleaning rules**

- Duration between 60 seconds and 3 hours
- 1 to 6 passengers
- Pickup and dropoff inside the NYC bounding box
- Distance between 0.1 and 100 km
- Speed at most 100 km/h
- Trips under 1 km/h over more than 1 km are removed

## Features

| Group | Features |
|---|---|
| Base | vendor, passengers, pickup/dropoff coordinates, store-and-forward flag, haversine distance, hour, day of week, month, weekend flag |
| Time | cyclical hour and weekday (sin/cos), rush hour flag, night flag |
| Geographic | Manhattan distance, direction (sin/cos), airport flag, pickup/dropoff distance from Times Square |

Geographic features gave the largest improvement.

## Results

| Model | Test R² | RMSLE | MAE (s) |
|---|---|---|---|
| Linear Regression | 0.546 | 0.492 | 324 |
| Decision Tree (depth 12) | 0.724 | 0.384 | 220 |
| Random Forest (tuned) | 0.788 | n/a | 189 |
| HistGradientBoosting | 0.807 | 0.321 | 180 |
| XGBoost | 0.811 | 0.317 | 177 |
| **LightGBM (selected)** | **0.810** | **0.318** | **179** |

LightGBM was selected for having the highest cross-validation R² (0.8071). XGBoost is practically equal to it.

`distance_km` is by far the most important feature (permutation importance, measured on the tuned Random Forest).

## Getting Started

The notebook was written for **Google Colab**.

1. Open `Final_NYC_Taxi_Preprocessing_ipynb__.ipynb` in Colab.
2. Upload `NYC_Taxi_Trip_Duration_60000.csv` to the working directory.
3. Run all cells in order, and allow Google Drive access when asked.
4. Outputs are saved to `/content/drive/MyDrive/NYC_Taxi_ML`.
5. Run the final cell to launch the web demo.

> **Note:** `final_model.joblib` and `model_comparison.csv` are saved only in the Colab session. Download them before it ends.

## Web Demo

Choose pickup and dropoff (a listed landmark or coordinates), date, hour, passengers, vendor and store-and-forward flag. The app returns the predicted duration and straight-line distance.

## Tech Stack

Python, pandas, NumPy, Matplotlib, seaborn, geopy, scikit-learn, XGBoost, LightGBM, joblib, Gradio

## Limitations

- Distances are geometric estimates, not road routes
- No traffic, weather or incident data
- Data covers January to June only
- The train/test split is random, not time-based
- The test set was reused across comparisons, so the score may be slightly optimistic
- Cleaning used duration and speed on all rows, so results may be optimistic for raw data

## Future Work

- Add road distance, weather and traffic data
- Use a time-based split and a final untouched test set
- Tune the boosting models
- Pin library versions
