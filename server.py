# server.py
# The web server. It loads the trained models, receives a dataset from the browser,
# runs the SAME preprocessing as in training, predicts the RUL and sends the answer back.
#
# How to run:   python server.py      then open  http://127.0.0.1:8000
#
# Pages / API:
#   GET  /                 the web page (web/index.html)
#   GET  /figures/<name>   the plots made by train_model.py
#   GET  /api/info         which models are available
#   GET  /api/results      the saved training results (tables)
#   POST /api/predict      upload a dataset -> predictions
#   GET  /api/prep         raw vs normalised sensor values of one engine (for the preprocessing tab)

import os
import json
import uuid
import threading
import webbrowser
import joblib
import numpy as np
import pandas as pd
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import preprocessing as prep
from metrics import mae, rmse, nasa_score

FOLDER = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------
# load the trained models (made by train_model.py)
# ---------------------------------------------------------------
bundles = {}
for fd in [1, 2, 3, 4]:
    path = os.path.join(FOLDER, "models", "FD00" + str(fd) + ".joblib")
    if os.path.exists(path):
        bundles[fd] = joblib.load(path)
print("models loaded:", ["FD00" + str(f) for f in bundles])

# the last datasets that were uploaded (kept in memory for the preprocessing tab)
last_sessions = {}


def round_list(values, digits=1):
    return [round(float(v), digits) for v in values]


# ---------------------------------------------------------------
# prediction
# ---------------------------------------------------------------
def run_prediction(fd, data_text, rul_text, run_to_failure):
    bundle = bundles[fd]
    df = prep.read_text(data_text)

    # add the true RUL if we can (needed to calculate the error)
    has_truth = False
    if rul_text.strip() != "":
        values = [float(v) for v in rul_text.split()]
        if len(values) != df["unit"].nunique():
            raise ValueError("The RUL file has " + str(len(values)) + " values but the dataset has " +
                             str(df["unit"].nunique()) + " engines.")
        df = prep.add_rul_to_test(df, values)
        has_truth = True
    elif run_to_failure:
        df = prep.add_rul_to_train(df)
        has_truth = True

    # same preprocessing as in training
    normalised = prep.apply_normaliser(df, bundle["normaliser"])
    features = prep.make_features(normalised)        # one row for every cycle of every engine
    X = features["X"]

    cap = prep.RUL_CAP
    predicted = np.clip(bundle["model"].predict(X), 0, cap)
    low = np.clip(np.minimum(bundle["low_model"].predict(X), predicted), 0, cap)
    high = np.clip(np.maximum(bundle["high_model"].predict(X), predicted), 0, cap)

    # put the numbers of each engine together
    engines = []
    for unit in np.unique(features["unit"]):
        pick = features["unit"] == unit
        item = {"unit": int(unit), "cycle": features["cycle"][pick].tolist(),
                "pred": round_list(predicted[pick]), "low": round_list(low[pick]), "high": round_list(high[pick])}
        if has_truth:
            item["true"] = round_list(features["rul"][pick])
        engines.append(item)

    answer = {"fd": fd, "cap": cap, "n_rows": int(len(df)), "n_engines": len(engines), "engines": engines}

    # error numbers
    if has_truth:
        if rul_text.strip() != "":
            # NASA benchmark way: only the last cycle of each engine
            last_rows = [len(e["cycle"]) - 1 for e in engines]
            true_values = np.array([e["true"][i] for e, i in zip(engines, last_rows)])
            pred_values = np.array([e["pred"][i] for e, i in zip(engines, last_rows)])
            how = "Last recorded cycle of every engine compared with the official RUL file (NASA benchmark way)"
        else:
            true_values = np.minimum(features["rul"], cap)
            pred_values = predicted
            how = "Every cycle of every engine (true RUL capped at " + str(cap) + ")"
        answer["metrics"] = {"MAE": mae(true_values, pred_values), "RMSE": rmse(true_values, pred_values),
                             "NASA_score": nasa_score(true_values, pred_values), "n": int(len(true_values)), "how": how}

    session_id = uuid.uuid4().hex[:8]
    last_sessions[session_id] = (fd, df, normalised)
    if len(last_sessions) > 3:                      # keep only the last 3 datasets in memory
        last_sessions.pop(list(last_sessions.keys())[0])
    answer["session"] = session_id
    return answer


# ---------------------------------------------------------------
# saved results of the training
# ---------------------------------------------------------------
def read_csv_rows(path):
    if os.path.exists(path):
        return pd.read_csv(path).to_dict("records")
    return []


def get_results():
    out = {}
    for fd in [1, 2, 3, 4]:
        name = "FD00" + str(fd)
        folder = os.path.join(FOLDER, "results", name)
        if not os.path.exists(folder):
            continue
        extra = {}
        if os.path.exists(os.path.join(folder, "extra.json")):
            extra = json.load(open(os.path.join(folder, "extra.json")))
        # metrics of the final model (calculated from the saved test predictions)
        final = {}
        pred_path = os.path.join(folder, "test_predictions.csv")
        if os.path.exists(pred_path):
            preds = pd.read_csv(pred_path)
            final = {"MAE": mae(preds["true_RUL"], preds["Final LightGBM"]),
                     "RMSE": rmse(preds["true_RUL"], preds["Final LightGBM"]),
                     "NASA_score": nasa_score(preds["true_RUL"], preds["Final LightGBM"])}
        out[name] = {"final": final,
                     "models": read_csv_rows(os.path.join(folder, "metrics_table.csv")),
                     "by_range": read_csv_rows(os.path.join(folder, "error_by_rul_range.csv")),
                     "early": read_csv_rows(os.path.join(folder, "early_failure_analysis.csv")),
                     "extra": extra,
                     "figures": [f for f in sorted(os.listdir(os.path.join(FOLDER, "figures"))) if f.startswith(name)]}
    return out


def get_prep_view(session_id, unit):
    fd, df, normalised = last_sessions[session_id]
    pick = df["unit"] == unit
    return {"cycle": df.loc[pick, "cycle"].tolist(), "sensors": prep.SENSORS,
            "raw": {s: round_list(df.loc[pick, s], 3) for s in prep.SENSORS},
            "normalised": {s: round_list(normalised.loc[pick, s], 3) for s in prep.SENSORS},
            "conditions": prep.N_CONDITIONS[fd]}


# ---------------------------------------------------------------
# the web server
# ---------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):

    def log_message(self, *args):
        pass                                            # no log lines in the terminal

    def reply(self, code, body, content_type="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, content_type):
        if os.path.isfile(path):
            self.reply(200, open(path, "rb").read(), content_type)
        else:
            self.reply(404, {"error": "file not found"})

    def do_GET(self):
        url = urlparse(self.path)
        try:
            if url.path == "/" or url.path == "/index.html":
                self.send_file(os.path.join(FOLDER, "web", "index.html"), "text/html; charset=utf-8")
            elif url.path.startswith("/figures/"):
                self.send_file(os.path.join(FOLDER, "figures", os.path.basename(url.path)), "image/png")
            elif url.path == "/api/info":
                self.reply(200, {"models": ["FD00" + str(f) for f in bundles],
                                 "samples": [f for f in ["FD001", "FD002", "FD003", "FD004"]
                                             if os.path.exists(os.path.join(FOLDER, "data", "test_" + f + ".txt"))]})
            elif url.path == "/api/results":
                self.reply(200, get_results())
            elif url.path == "/api/prep":
                query = parse_qs(url.query)
                self.reply(200, get_prep_view(query["session"][0], int(query["unit"][0])))
            else:
                self.reply(404, {"error": "not found"})
        except Exception as error:
            self.reply(500, {"error": str(error)})

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            self.reply(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            request = json.loads(self.rfile.read(length))
            fd = int(request.get("fd", 1))
            if fd not in bundles:
                raise ValueError("No trained model for FD00" + str(fd) + ". Run: python train_model.py " + str(fd))

            if request.get("sample"):
                # use the NASA test file that comes with the project
                name = "FD00" + str(fd)
                data_text = open(os.path.join(FOLDER, "data", "test_" + name + ".txt")).read()
                rul_text = open(os.path.join(FOLDER, "data", "RUL_" + name + ".txt")).read()
                run_to_failure = False
            else:
                data_text = request.get("data", "")
                rul_text = request.get("rul", "")
                run_to_failure = bool(request.get("run_to_failure", False))

            self.reply(200, run_prediction(fd, data_text, rul_text, run_to_failure))
        except ValueError as error:
            self.reply(400, {"error": str(error)})
        except Exception as error:
            self.reply(500, {"error": type(error).__name__ + ": " + str(error)})


if __name__ == "__main__":
    # 1. Use the cloud's PORT, fallback to 8000 for local
    port = int(os.environ.get("PORT", 8000))
    
    # 2. Bind to 0.0.0.0 (allows cloud proxy to connect)
    address = ("0.0.0.0", port)
    server = None
    while server is None:
        try:
            server = ThreadingHTTPServer(address, Handler)
        except OSError:
            if "PORT" in os.environ:
                raise # Cloud assigns one port, if it fails, stop.
            port = port + 1 # Local: port busy -> try the next one
            address = ("0.0.0.0", port)

    # 3. Only open a browser if running locally
    if "PORT" not in os.environ:
        local_url = f"http://127.0.0.1:{port}"
        print(f"Web interface running at {local_url}   (press Ctrl+C to stop)")
        threading.Timer(1.0, lambda: webbrowser.open(local_url)).start()
    else:
        print(f"Cloud Web interface running on port {port}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")