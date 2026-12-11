# train_model.py
# Trains and tests the RUL (Remaining Useful Life) models for one NASA C-MAPSS subset.
#
# How to run:   python train_model.py 1        (1 = FD001, 2 = FD002, 3 = FD003, 4 = FD004)
#
# Steps in this file:
#   1. read the data and add the RUL labels
#   2. split the training engines into train (80%) and validation (20%)   <- split by ENGINE, not by row
#   3. preprocess (normalise + smooth + sliding window features)          <- see preprocessing.py
#   4. train 5 regression models and compare them (this is the "model comparison")
#   5. test on the official test set and calculate MAE, RMSE and NASA score
#   6. error analysis (error vs distance to failure, early failing engines)
#   7. train the final model (LightGBM) on all training engines and save it for the web interface

import sys
import os
import time
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

import preprocessing as prep
from metrics import mae, rmse, nasa_score

# ---------------------------------------------------------------
# 0. which subset?
# ---------------------------------------------------------------
fd = 1
if len(sys.argv) > 1:
    fd = int(sys.argv[1])
name = "FD00" + str(fd)
print("=== Training on", name, "===")

os.makedirs("models", exist_ok=True)
os.makedirs("results/" + name, exist_ok=True)
os.makedirs("figures", exist_ok=True)

# ---------------------------------------------------------------
# 1. read the data
# ---------------------------------------------------------------
train_df = prep.read_file("data/train_" + name + ".txt")
test_df = prep.read_file("data/test_" + name + ".txt")
rul_at_end = np.loadtxt("data/RUL_" + name + ".txt")

train_df = prep.add_rul_to_train(train_df)
test_df = prep.add_rul_to_test(test_df, rul_at_end)
print("train rows:", len(train_df), "| engines:", train_df["unit"].nunique())
print("test rows:", len(test_df), "| engines:", test_df["unit"].nunique())

# ---------------------------------------------------------------
# 2. split engines into train / validation  (80% / 20%)
#    We split by engine number. If we split by random rows, the same engine would be in both parts
#    and the validation score would look better than it really is (data leakage).
# ---------------------------------------------------------------
all_units = train_df["unit"].unique()
np.random.seed(42)
np.random.shuffle(all_units)
n_val = int(len(all_units) * 0.2)
val_units = all_units[:n_val]
train_units = all_units[n_val:]

part_train = train_df[train_df["unit"].isin(train_units)]
part_val = train_df[train_df["unit"].isin(val_units)]

# ---------------------------------------------------------------
# 3. preprocessing
#    The normaliser (mean/std of each sensor) is learned ONLY from the training engines.
# ---------------------------------------------------------------
normaliser = prep.fit_normaliser(part_train, prep.N_CONDITIONS[fd])

t0 = time.time()
tr = prep.make_features(prep.apply_normaliser(part_train, normaliser))
va = prep.make_features(prep.apply_normaliser(part_val, normaliser))
# for the test set only the LAST cycle of every engine is used (NASA benchmark rule)
te = prep.make_features(prep.apply_normaliser(test_df, normaliser), only_last_cycle=True)
print("features done in", round(time.time() - t0), "s | train", tr["X"].shape, "val", va["X"].shape, "test", te["X"].shape)

# the model learns the CAPPED rul (max 125)
y_train = np.minimum(tr["rul"], prep.RUL_CAP)
y_val = np.minimum(va["rul"], prep.RUL_CAP)
y_test_true = te["rul"]                      # the real RUL from the RUL file (not capped)

# ---------------------------------------------------------------
# 4. the models we compare
# ---------------------------------------------------------------
models = {
    "Ridge (linear)": make_pipeline(StandardScaler(), Ridge(alpha=10)),
    "SVR": make_pipeline(StandardScaler(), SVR(C=100, epsilon=1.0)),
    "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=0.33, random_state=0),
    "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                            colsample_bytree=0.7, random_state=0),
    "LightGBM": LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.7, random_state=0, verbose=-1),
}

rows = []
test_predictions = {"unit": te["unit"], "cycles_flown": te["cycle"], "true_RUL": y_test_true}

for model_name in models:
    model = models[model_name]
    X_fit = tr["X"]
    y_fit = y_train
    if model_name == "SVR" and len(X_fit) > 8000:
        # SVR is very slow on big data, so it learns from 8000 random rows only
        pick = np.random.RandomState(0).choice(len(X_fit), 8000, replace=False)
        X_fit = X_fit[pick]
        y_fit = y_train[pick]

    t0 = time.time()
    model.fit(X_fit, y_fit)

    # a RUL can never be below 0 or above the cap, so we clip the predictions
    val_pred = np.clip(model.predict(va["X"]), 0, prep.RUL_CAP)
    test_pred = np.clip(model.predict(te["X"]), 0, prep.RUL_CAP)
    test_predictions[model_name] = test_pred

    row = {"model": model_name,
           "val_RMSE": rmse(y_val, val_pred),
           "MAE": mae(y_test_true, test_pred),
           "RMSE": rmse(y_test_true, test_pred),
           "NASA_score": nasa_score(y_test_true, test_pred)}
    rows.append(row)
    print("  %-15s val RMSE %6.2f | test MAE %6.2f  RMSE %6.2f  NASA score %9.1f  (%ds)" %
          (model_name, row["val_RMSE"], row["MAE"], row["RMSE"], row["NASA_score"], time.time() - t0))

table = pd.DataFrame(rows).sort_values("RMSE")
table.to_csv("results/" + name + "/metrics_table.csv", index=False)

# ---------------------------------------------------------------
# 5. final model = LightGBM (best or close to best validation error on every subset, and fast).
#    We train it again on ALL training engines, plus two extra LightGBM models that predict the
#    10th and 90th percentile. Together they give a RUL range ("80% interval").
# ---------------------------------------------------------------
print("training the final LightGBM model on all training engines ...")
full_normaliser = prep.fit_normaliser(train_df, prep.N_CONDITIONS[fd])
full = prep.make_features(prep.apply_normaliser(train_df, full_normaliser))
y_full = np.minimum(full["rul"], prep.RUL_CAP)
te_full = prep.make_features(prep.apply_normaliser(test_df, full_normaliser), only_last_cycle=True)

settings = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.7, random_state=0, verbose=-1)
final_model = LGBMRegressor(**settings).fit(full["X"], y_full)
low_model = LGBMRegressor(objective="quantile", alpha=0.1, **settings).fit(full["X"], y_full)
high_model = LGBMRegressor(objective="quantile", alpha=0.9, **settings).fit(full["X"], y_full)

final_pred = np.clip(final_model.predict(te_full["X"]), 0, prep.RUL_CAP)
low = np.clip(np.minimum(low_model.predict(te_full["X"]), final_pred), 0, prep.RUL_CAP)
high = np.clip(np.maximum(high_model.predict(te_full["X"]), final_pred), 0, prep.RUL_CAP)
inside = (np.minimum(y_test_true, prep.RUL_CAP) >= low) & (np.minimum(y_test_true, prep.RUL_CAP) <= high)
print("final LightGBM test: MAE %.2f RMSE %.2f NASA %.1f | interval coverage %.0f%%" %
      (mae(y_test_true, final_pred), rmse(y_test_true, final_pred), nasa_score(y_test_true, final_pred), inside.mean() * 100))

test_predictions["Final LightGBM"] = final_pred
test_predictions["low"] = low
test_predictions["high"] = high
pd.DataFrame(test_predictions).to_csv("results/" + name + "/test_predictions.csv", index=False)

joblib.dump({"model": final_model, "low_model": low_model, "high_model": high_model,
             "normaliser": full_normaliser, "fd": fd}, "models/" + name + ".joblib", compress=3)

# ---------------------------------------------------------------
# 6. error analysis of the final model
# ---------------------------------------------------------------
# (a) error for engines close to failure vs far from failure
bins = [(0, 25), (25, 50), (50, 75), (75, 100), (100, 10000)]
bin_rows = []
for low_edge, high_edge in bins:
    pick = (y_test_true >= low_edge) & (y_test_true < high_edge)
    if pick.sum() == 0:
        continue
    diff = final_pred[pick] - y_test_true[pick]
    label = str(low_edge) + "-" + (str(high_edge) if high_edge < 10000 else "more")
    bin_rows.append({"true_RUL_range": label, "engines": int(pick.sum()), "MAE": float(np.abs(diff).mean()),
                     "bias": float(diff.mean()), "late_percent": float((diff > 0).mean() * 100)})
pd.DataFrame(bin_rows).to_csv("results/" + name + "/error_by_rul_range.csv", index=False)

# (b) early failure analysis: engines that fail young (shortest 25% of total life)
total_life = te["cycle"] + y_test_true
limit = np.percentile(total_life, 25)
early = total_life <= limit
group_rows = []
for group_name, pick in [("early failing engines", early), ("other engines", ~early)]:
    diff = final_pred[pick] - y_test_true[pick]
    group_rows.append({"group": group_name, "engines": int(pick.sum()), "avg_total_life": float(total_life[pick].mean()),
                       "MAE": float(np.abs(diff).mean()), "RMSE": rmse(y_test_true[pick], final_pred[pick]),
                       "late_percent": float((diff > 0).mean() * 100)})
pd.DataFrame(group_rows).to_csv("results/" + name + "/early_failure_analysis.csv", index=False)

extra = {"interval_coverage": float(inside.mean()), "interval_width": float((high - low).mean()),
         "rmse_vs_capped_truth": rmse(np.minimum(y_test_true, prep.RUL_CAP), final_pred),
         "engines_above_cap_percent": float((y_test_true > prep.RUL_CAP).mean() * 100)}
with open("results/" + name + "/extra.json", "w") as f:
    json.dump(extra, f, indent=2)

# ---------------------------------------------------------------
# 7. plots
# ---------------------------------------------------------------
# plot 1: predicted vs actual RUL for all test engines
plt.figure(figsize=(5, 5))
plt.scatter(y_test_true, final_pred, s=18, alpha=0.7)
top = max(y_test_true.max(), final_pred.max()) + 5
plt.plot([0, top], [0, top], "k--", label="perfect prediction")
plt.xlabel("True RUL (cycles)")
plt.ylabel("Predicted RUL (cycles)")
plt.title(name + ": predicted vs actual RUL")
plt.legend()
plt.tight_layout()
plt.savefig("figures/" + name + "_pred_vs_actual.png", dpi=110)
plt.close()

# plot 2: model comparison (RMSE)
plt.figure(figsize=(6.5, 3.5))
sorted_table = table.sort_values("RMSE", ascending=False)
plt.barh(sorted_table["model"], sorted_table["RMSE"], color="#3b6ea5")
for i, v in enumerate(sorted_table["RMSE"]):
    plt.text(v + 0.2, i, "%.1f" % v, va="center", fontsize=8)
plt.xlabel("Test RMSE (cycles) - lower is better")
plt.title(name + ": model comparison")
plt.tight_layout()
plt.savefig("figures/" + name + "_model_comparison.png", dpi=110)
plt.close()

# plot 3: error vs distance to failure
bin_table = pd.DataFrame(bin_rows)
plt.figure(figsize=(6, 3.5))
plt.bar(bin_table["true_RUL_range"], bin_table["MAE"], color="#c0562b")
plt.xlabel("True RUL range (cycles left)")
plt.ylabel("MAE (cycles)")
plt.title(name + ": error is small close to failure")
plt.tight_layout()
plt.savefig("figures/" + name + "_error_by_range.png", dpi=110)
plt.close()

# plot 4: degradation curves = predicted RUL at every cycle for 4 test engines (those with the longest history)
engine_lengths = test_df.groupby("unit")["cycle"].max().sort_values(ascending=False)
show_units = list(engine_lengths.index[:4])
test_norm = prep.apply_normaliser(test_df[test_df["unit"].isin(show_units)], full_normaliser)
curves = prep.make_features(test_norm)
curve_pred = np.clip(final_model.predict(curves["X"]), 0, prep.RUL_CAP)
plt.figure(figsize=(9, 5.5))
for i, u in enumerate(show_units):
    plt.subplot(2, 2, i + 1)
    pick = curves["unit"] == u
    plt.plot(curves["cycle"][pick], curve_pred[pick], label="predicted")
    plt.plot(curves["cycle"][pick], np.minimum(curves["rul"][pick], prep.RUL_CAP), "k--", label="actual (capped)")
    plt.title("Engine " + str(u))
    plt.xlabel("cycle")
    plt.ylabel("RUL")
    if i == 0:
        plt.legend(fontsize=7)
plt.suptitle(name + ": predicted vs actual degradation curves (test engines)")
plt.tight_layout()
plt.savefig("figures/" + name + "_degradation_curves.png", dpi=110)
plt.close()

print("done. Saved models/" + name + ".joblib, results/" + name + "/ and figures/" + name + "_*.png")
