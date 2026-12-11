# Aero-Engine RUL Prediction (SIH26054) - web interface + model

Predicts the Remaining Useful Life (RUL, in flight cycles) of turbofan engines from sensor data (NASA C-MAPSS, FD001-FD004).
Upload a dataset in the browser and see the predictions, alerts and errors live.

## Run it (Windows)
1. Install Python 3.10 or newer (tick "Add Python to PATH").
2. Open this folder in PowerShell and run:
   ```
   python -m pip install -r requirements.txt
   python server.py
   ```
   (or just double-click `run.bat`). The browser opens at http://127.0.0.1:8000
   If it does not, open that address yourself. Stop with Ctrl+C.

The trained models are already in `models/`, so nothing has to be trained to use the interface.

## Re-train the models (optional, about 10 minutes for all four)
```
python train_model.py 1
python train_model.py 2
python train_model.py 3
python train_model.py 4
```
This rewrites `models/`, `results/` and `figures/`.

## Files
| File | What it does |
|---|---|
| `preprocessing.py` | reading the data, RUL labels, removing sensors, normalising, smoothing, sliding-window features |
| `train_model.py` | engine split, 5-model comparison, final LightGBM, error analysis, plots |
| `metrics.py` | MAE, RMSE, NASA score |
| `server.py` | web server: loads models, runs the same preprocessing on an uploaded file, returns predictions |
| `web/index.html` | the web page (built with AI help) |
| `data/` | NASA C-MAPSS files (train, test, RUL) |
| `models/`, `results/`, `figures/` | outputs of `train_model.py` |

## Using your own file
* NASA format: a `.txt` with 26 columns and no header (unit, cycle, 3 settings, 21 sensors), or a `.csv` with the column names
  `unit, cycle, op1, op2, op3, s1 ... s21`.
* Pick the model that matches the engine type (FD001/FD003 = 1 flight condition, FD002/FD004 = 6).
* To see errors, also give the RUL file (one number per engine) or tick "run-to-failure".

## Data preprocessing and why
1. **Drop 7 constant sensors** (s1, s5, s6, s10, s16, s18, s19): they never change, so they carry no wear information.
2. **RUL label** = last cycle - current cycle for training engines; capped at 125, because a nearly new engine shows no visible wear.
3. **Normalise per flight condition**: value - mean / std. FD002/FD004 mix 6 flight conditions (found with KMeans on the 3 settings) that shift
   the sensors more than wear does. Mean/std come from training engines only.
4. **Smooth**: moving average over the last 5 cycles (past only).
5. **Sliding window features**: last 30 cycles -> mean, std, min, max, slope, last value per sensor + cycle number = 85 features.
6. **Split by engine** (80% train / 20% validation), never by row, to avoid leakage.

## Models
Ridge, SVR, Random Forest, XGBoost and LightGBM are compared (`results/FD00x/metrics_table.csv`). The web interface uses **LightGBM**:
best validation RMSE on FD001 and FD003, and within 0.01 RMSE of XGBoost on FD002/FD004. Two extra LightGBM models (10th and 90th percentile)
give the "likely range".

## Limitations
* Single random seed and validation split, no hyperparameter tuning.
* The "likely range" is not calibrated: it contains the true RUL for only about 59-67% of test engines (the 10-90 percentile band is meant to be 80%).
* The model predicts a capped RUL (max 125). FD002/FD004 have many test engines above that, which inflates their RMSE (25-26 against about 13 vs the capped truth).
* Deep-learning models (LSTM etc.) are not included.
