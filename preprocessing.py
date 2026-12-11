# preprocessing.py
# All data preparation steps for the NASA C-MAPSS turbofan dataset.
# Used by train_model.py (training) and server.py (web interface), so both treat data in exactly the same way.

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
# The files have 26 columns and no header: unit, cycle, 3 operating settings, 21 sensors
COLUMN_NAMES = ["unit", "cycle", "op1", "op2", "op3"] + ["s" + str(i) for i in range(1, 22)]
SETTING_COLUMNS = ["op1", "op2", "op3"]

# These 7 sensors never change during the engine life (flat lines), so they carry no information
USELESS_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
SENSORS = [s for s in ["s" + str(i) for i in range(1, 22)] if s not in USELESS_SENSORS]   # 14 sensors left

WINDOW = 30         # the model looks at the last 30 cycles
RUL_CAP = 125       # RUL above this value is treated as 125 (explained in README)
SMOOTH = 5          # moving average over 5 cycles to remove noise
N_CONDITIONS = {1: 1, 2: 6, 3: 1, 4: 6}    # FD002 and FD004 have 6 flight conditions, FD001 and FD003 have 1


# ---------------------------------------------------------------
# Step 1: read the file
# ---------------------------------------------------------------
def read_text(text):
    """Turn the text of a C-MAPSS file (or a csv with header names) into a DataFrame."""
    text = text.strip()
    if text == "":
        raise ValueError("The dataset is empty.")
    first_value = text.splitlines()[0].replace(",", " ").split()[0]
    try:
        float(first_value)
        has_header = False
    except ValueError:
        has_header = True

    if has_header:
        from io import StringIO
        df = pd.read_csv(StringIO(text))
        df.columns = [c.strip() for c in df.columns]
        if "unit" not in df.columns:
            df["unit"] = 1
        if "cycle" not in df.columns:
            df["cycle"] = np.arange(1, len(df) + 1)
        missing = [c for c in SETTING_COLUMNS + SENSORS if c not in df.columns]
        if len(missing) > 0:
            raise ValueError("Missing columns: " + ", ".join(missing))
    else:
        from io import StringIO
        df = pd.read_csv(StringIO(text), sep=r"[\s,]+", header=None, engine="python")
        df = df.dropna(axis=1, how="all")          # the original files have a space at the end of each line
        if df.shape[1] < 26:
            raise ValueError("Expected 26 columns (unit, cycle, 3 settings, 21 sensors) but found " + str(df.shape[1]))
        df = df.iloc[:, :26]
        df.columns = COLUMN_NAMES

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["unit", "cycle"] + SETTING_COLUMNS + SENSORS)
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    return df


def read_file(path):
    with open(path) as f:
        return read_text(f.read())


# ---------------------------------------------------------------
# Step 2: RUL labels
# ---------------------------------------------------------------
def add_rul_to_train(df):
    """Training engines run until failure, so RUL = (last cycle of the engine) - (current cycle)."""
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    df = df.copy()
    df["RUL"] = last_cycle - df["cycle"]
    df["RUL_capped"] = df["RUL"].clip(upper=RUL_CAP)      # the value the model learns
    return df


def add_rul_to_test(df, rul_at_end):
    """Test engines stop before failure. The RUL file tells the real RUL after the last cycle of each engine."""
    df = df.copy()
    units = sorted(df["unit"].unique())
    end_rul = dict(zip(units, rul_at_end))
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = df["unit"].map(end_rul) + (last_cycle - df["cycle"])
    df["RUL_capped"] = df["RUL"].clip(upper=RUL_CAP)
    return df


# ---------------------------------------------------------------
# Step 3: normalisation (done separately for every flight condition) + smoothing
# ---------------------------------------------------------------
def fit_normaliser(train_df, n_conditions):
    """Learn the mean and std of each sensor from the TRAINING engines only.
    If there are 6 flight conditions we first find the 6 groups with KMeans (on the 3 operating settings)
    and learn separate mean/std for each group."""
    kmeans = None
    if n_conditions > 1:
        kmeans = KMeans(n_clusters=n_conditions, n_init=10, random_state=0)
        kmeans.fit(train_df[SETTING_COLUMNS].values)
        group = kmeans.predict(train_df[SETTING_COLUMNS].values)
    else:
        group = np.zeros(len(train_df), dtype=int)

    means = np.zeros((n_conditions, len(SENSORS)))
    stds = np.ones((n_conditions, len(SENSORS)))
    for g in range(n_conditions):
        rows = train_df[SENSORS].values[group == g]
        means[g] = rows.mean(axis=0)
        stds[g] = rows.std(axis=0)
    stds[stds < 1e-8] = 1.0        # avoid dividing by zero
    return {"kmeans": kmeans, "means": means, "stds": stds, "n_conditions": n_conditions}


def apply_normaliser(df, normaliser):
    """Normalise every sensor: (value - mean) / std of its flight condition, then smooth with a moving average."""
    df = df.copy()
    if normaliser["kmeans"] is not None:
        group = normaliser["kmeans"].predict(df[SETTING_COLUMNS].values)
    else:
        group = np.zeros(len(df), dtype=int)

    values = df[SENSORS].values
    df[SENSORS] = (values - normaliser["means"][group]) / normaliser["stds"][group]

    # moving average of the last SMOOTH cycles of the same engine (only looks backwards, never at the future)
    df[SENSORS] = df.groupby("unit")[SENSORS].transform(lambda col: col.rolling(SMOOTH, min_periods=1).mean())
    return df


# ---------------------------------------------------------------
# Step 4: sliding window features
# ---------------------------------------------------------------
FEATURE_NAMES = []
for stat in ["mean", "std", "min", "max", "slope", "last"]:
    for s in SENSORS:
        FEATURE_NAMES.append(s + "_" + stat)
FEATURE_NAMES.append("cycle")


def make_features(df, only_last_cycle=False):
    """For every cycle of every engine, look at the last WINDOW cycles and calculate 6 numbers per sensor.
    Returns X (features), plus the unit, cycle and RUL (if available) of every row.
    only_last_cycle=True gives one row per engine (used for the test set, as in the NASA benchmark)."""
    all_features = []
    all_units = []
    all_cycles = []
    all_rul = []
    x_axis = np.arange(WINDOW)

    for unit in df["unit"].unique():
        engine = df[df["unit"] == unit]
        sensor_values = engine[SENSORS].values
        cycles = engine["cycle"].values

        # at the start of the engine there are fewer than 30 cycles, so repeat the first row to fill the window
        padding = np.repeat(sensor_values[:1], WINDOW - 1, axis=0)
        padded = np.vstack([padding, sensor_values])

        if only_last_cycle:
            positions = [len(engine) - 1]
        else:
            positions = range(len(engine))

        for t in positions:
            window = padded[t: t + WINDOW]                    # shape (30, 14)
            slope = np.polyfit(x_axis, window, 1)[0]          # straight-line trend of each sensor
            row = np.concatenate([window.mean(axis=0), window.std(axis=0), window.min(axis=0),
                                  window.max(axis=0), slope, window[-1], [cycles[t]]])
            all_features.append(row)
            all_units.append(unit)
            all_cycles.append(cycles[t])
            if "RUL" in engine.columns:
                all_rul.append(engine["RUL"].values[t])

    X = np.array(all_features)
    result = {"X": X, "unit": np.array(all_units), "cycle": np.array(all_cycles)}
    if len(all_rul) > 0:
        result["rul"] = np.array(all_rul, dtype=float)
    return result
