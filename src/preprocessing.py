import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from datetime import datetime

TRAIN_PATH = r"C:\Users\aqua\Desktop\projects\timeseries_anomaly_detection\dummy_stream_100k.json"
TEST_PATH  = r"C:\Users\aqua\Desktop\projects\timeseries_anomaly_detection\stream_800k.json"
OUT_DIR    = r"C:\Users\aqua\Desktop\projects\timeseries_anomaly_detection\artifacts"
WINDOW     = 64
STRIDE     = 1
UNSEEN     = "skip"   

np.random.seed(42)

iso_formats = [
    "%Y-%m-%dT%H:%M:%S.%fZ",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
]

def parse_time(ts: str) -> float:
    for fmt in iso_formats:
        try:
            return datetime.strptime(ts, fmt).timestamp()
        except ValueError:
            continue

def load_json(path: str) -> pd.DataFrame:
    df = pd.read_json(path, orient="records")
    if "anomaly" not in df.columns:
        df["anomaly"] = 0
    return df.sort_values("timestamp").reset_index(drop=True)

def fit_scalers_per_source(df: pd.DataFrame, value_col="value"):
    scalers = {}
    for src, g in df.groupby("source"):
        sc = StandardScaler().fit(g[[value_col]].to_numpy())
        scalers[src] = sc
    return scalers

def apply_scalers_per_source(df: pd.DataFrame, scalers, value_col="value", out_col="value_scaled", unseen="skip"):
    df = df.copy()
    out = np.empty(len(df), dtype=np.float32) 
    out[:] = np.nan
    for src, idx in df.groupby("source").groups.items():
        vals = df.loc[idx, [value_col]].to_numpy()  
        if src in scalers:
            out[idx] = scalers[src].transform(vals).ravel()
        else:
            if unseen == "fit":
                sc = StandardScaler().fit(vals)      
                out[idx] = sc.transform(vals).ravel()
    df[out_col] = out
    df = df[pd.notna(df[out_col])].reset_index(drop=True)
    return df

def make_windows_per_source(
    df: pd.DataFrame,
    value_col="value_scaled",
    label_col="anomaly",
    window_size=64,
    stride=1,
    frac_threshold=0.2,   
    add_delta_t=True
):
    X, y, meta = [], [], []

    if not np.issubdtype(df["timestamp"].dtype, np.datetime64):
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    for src, g in df.groupby("source", sort=False):
        g = g.sort_values("timestamp").reset_index(drop=True)

        v = g[value_col].to_numpy(dtype=np.float32)      
        a = g[label_col].to_numpy(dtype=np.int32)        
        ts = g["timestamp"].to_numpy(dtype="datetime64[s]")
        ts_sec = ts.astype("datetime64[s]").astype(np.int64).astype(np.float32)

        if add_delta_t:
            dt = np.diff(ts_sec, prepend=ts_sec[0]).astype(np.float32)
            dt = np.maximum(dt, 0.0)                 
            dt_log = np.log1p(dt)                    

            mu  = np.median(dt_log)
            mad = np.median(np.abs(dt_log - mu))
            scale = mad * 1.4826

            if (not np.isfinite(scale)) or (scale < 1e-3):
                dt_norm = np.zeros_like(dt, dtype=np.float32)
            else:
                dt_norm = (dt_log - mu) / scale
                dt_norm = np.clip(dt_norm, -10.0, 10.0)   
        else:
            dt_norm = np.zeros_like(v, dtype=np.float32)

        if len(v) < window_size:
            continue

        for s in range(0, len(v) - window_size + 1, stride):
            sl = slice(s, s + window_size)

            frac = a[sl].mean()
            y.append(int(frac >= frac_threshold))

            feats = [v[sl]]
            if add_delta_t:
                feats.append(dt_norm[sl])
            win = np.stack(feats, axis=1)           
            X.append(win)

            t0, t1 = ts[s], ts[s + window_size - 1]
            dur = float(ts_sec[sl].max() - ts_sec[sl].min()) if window_size > 1 else 0.0
            rate = float(window_size / (dur + 1e-6))
            meta.append((src, t0, t1, rate, frac))

    X = np.asarray(X, dtype=np.float32)           
    y = np.asarray(y, dtype=np.int32)
    meta_df = pd.DataFrame(meta, columns=["source", "t_start", "t_end", "rate", "anomaly_frac"])
    return X, y, meta_df

def save_artifacts(X, y, meta_df, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir/"X.npy", X)
    np.save(outdir/"y.npy", y)
    meta_df.to_csv(outdir/"meta.csv", index=False)
    with open(outdir/"meta.json", "w", encoding="utf-8") as f:
        json.dump({"n_windows": int(X.shape[0]),
                   "windows_size": int(X.shape[1]),
                   "n_features": int(X.shape[2])}, f, indent=2)

def main():
    out = Path(OUT_DIR)

    train_df = load_json(TRAIN_PATH)
    test_df  = load_json(TEST_PATH)

    scalers = fit_scalers_per_source(train_df, value_col="value")
    train_scaled = apply_scalers_per_source(train_df, scalers, unseen=UNSEEN)
    test_scaled  = apply_scalers_per_source(test_df,  scalers, unseen=UNSEEN)

    X_train_all, y_train_all, meta_train = make_windows_per_source(
        train_scaled, window_size=WINDOW, stride=STRIDE
    )
    X_test, y_test, meta_test = make_windows_per_source(
        test_scaled,  window_size=WINDOW, stride=STRIDE
    )

    save_artifacts(X_train_all, y_train_all, meta_train, out/"train")
    save_artifacts(X_test,      y_test,      meta_test,  out/"test")

    print("Saved train:", (out/"train").resolve())
    print("Saved test :", (out/"test").resolve())
    
    base = Path(r"C:\Users\aqua\Desktop\projects\timeseries_anomaly_detection\artifacts")
    y = np.load(base/"train"/"y.npy")
    print("train y distribution:", {int(v): int((y==v).sum()) for v in np.unique(y)})

    meta = pd.read_csv(base/"train"/"meta.csv")
    print(meta.head())


if __name__ =="__main__":
    main()