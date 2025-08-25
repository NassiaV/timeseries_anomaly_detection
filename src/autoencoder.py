import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_fscore_support,
    classification_report
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


ARTIFACT_DIR   = r"C:\Users\aqua\Desktop\projects\timeseries_anomaly_detection\artifacts"
TRAIN_SUBDIR   = "train"
TEST_SUBDIR    = "test"
AE_SUBDIR      = "ae_results"

BATCH_SIZE     = 256
EPOCHS         = 40        
PATIENCE       = 5
LEARNING_RATE  = 1e-3
VAL_SPLIT      = 0.1
THRESHOLD_MODE = "roc"
PERCENTILE = 99.995      
SEED           = 42
LOSS_NAME      = "mse"         


def set_tf_deterministic(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.random.set_seed(seed)
    np.random.seed(seed)
    try:
        gpus = tf.config.list_physical_devices("GPU")
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

def load_split(dir_path: Path):
    X = np.load(dir_path / "X.npy").astype(np.float32)   
    y = np.load(dir_path / "y.npy").astype(np.int32)      
    meta = pd.read_csv(dir_path / "meta.csv")
    return X, y, meta

def build_conv1d_autoencoder(window_size: int, n_features: int = 1):
    inp = layers.Input(shape=(window_size, n_features))
    x = layers.Conv1D(32, 3, padding="same")(inp)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)

    x = layers.GlobalAveragePooling1D()(x)
    latent = layers.Dense(32, activation="linear", name="latent")(x)

    x = layers.Dense((window_size // 2) * 64)(latent)
    x = layers.Reshape((window_size // 2, 64))(x)
    x = layers.UpSampling1D(2)(x)
    x = layers.Conv1D(32, 3, padding="same")(x); x = layers.ReLU()(x)
    out = layers.Conv1D(n_features, 3, padding="same", activation="linear")(x)
    return keras.Model(inp, out, name="conv1d_autoencoder")

def make_tf_dataset(X, batch_size, shuffle=False, seed=42):
    ds = tf.data.Dataset.from_tensor_slices((X, X)) 
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(X), 10000), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

def reconstruction_errors(model, X, batch_size=1024):
    X_pred = model.predict(X, batch_size=batch_size, verbose=0)
    err = np.mean((X_pred - X) ** 2, axis=(1, 2))
    return err.astype(np.float32)

def pick_threshold(train_errors_normal, y_train=None, mode="percentile", pct=99.0):
    if mode == "percentile":
        thr = np.percentile(train_errors_normal, pct)
        return float(thr), {"mode": "percentile", "percentile": pct}
    else:
        if y_train is None or len(np.unique(y_train)) == 1:
            thr = np.percentile(train_errors_normal, 99.0)
            return float(thr), {"mode": "percentile-fallback", "percentile": 99.0}
        fpr, tpr, thrs = roc_curve(y_train, train_errors_normal)
        j = tpr - fpr; k = np.argmax(j)
        return float(thrs[k]), {"mode": "roc", "youden_J": float(j[k])}

def metrics_from_preds(errors, y_true, y_hat):
    auroc = roc_auc_score(y_true, errors) if len(np.unique(y_true)) > 1 else float("nan")
    auprc = average_precision_score(y_true, errors) if len(np.unique(y_true)) > 1 else float("nan")
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_hat, average="binary", zero_division=0)
    return {
        "AUROC": float(auroc),
        "AUPRC": float(auprc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "report": classification_report(y_true, y_hat, digits=4, zero_division=0)
    }

def main():
    set_tf_deterministic(SEED)

    base = Path(ARTIFACT_DIR)
    train_dir = base / TRAIN_SUBDIR
    test_dir  = base / TEST_SUBDIR
    out_dir   = base / AE_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train_all, y_train_all, meta_train = load_split(train_dir)
    X_test, y_test, meta_test = load_split(test_dir)
    _, w, f = X_train_all.shape
    print(f"[INFO] Train {X_train_all.shape}, Test {X_test.shape}")

    vals, cnts = np.unique(y_train_all, return_counts=True)
    print("[INFO] Train label distribution:", dict(zip(vals.tolist(), cnts.tolist())))

    normal_idx = np.where(y_train_all == 0)[0]
    use_all_for_training = False
    if len(normal_idx) == 0:
        print("[WARN] No y==0 windows in training. Falling back to unsupervised training on ALL train windows.")
        normal_idx = np.arange(len(y_train_all))
        use_all_for_training = True

    X_train_norm = X_train_all[normal_idx]

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X_train_norm))
    X_train_norm = X_train_norm[perm]

    split = max(1, int(len(X_train_norm) * (1 - VAL_SPLIT)))
    split = min(split, len(X_train_norm) - 1)  
    X_tr, X_val = X_train_norm[:split], X_train_norm[split:]

    ds_tr = make_tf_dataset(X_tr, BATCH_SIZE, shuffle=True, seed=SEED)
    ds_val = make_tf_dataset(X_val, BATCH_SIZE)

    model = build_conv1d_autoencoder(window_size=w, n_features=f)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss=LOSS_NAME)

    ckpt_path = out_dir / "best_ae.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True, mode="min"),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    ]

    history = model.fit(ds_tr, validation_data=ds_val, epochs=EPOCHS, callbacks=callbacks, verbose=1)
    pd.DataFrame(history.history).to_csv(out_dir / "history.csv", index=False)

    train_errors = reconstruction_errors(model, X_train_all)
    test_errors  = reconstruction_errors(model, X_test)
    np.save(out_dir / "train_errors.npy", train_errors)
    np.save(out_dir / "test_errors.npy",  test_errors)

    if THRESHOLD_MODE == "percentile":
        if use_all_for_training:
            thr_global, thr_info = pick_threshold(train_errors, mode="percentile", pct=PERCENTILE)
        else:
            thr_global, thr_info = pick_threshold(train_errors[y_train_all == 0], mode="percentile", pct=PERCENTILE)
    else:
        thr_global, thr_info = pick_threshold(train_errors, y_train=y_train_all, mode="roc")

    y_hat_train_global = (train_errors >= thr_global).astype(int)
    y_hat_test_global  = (test_errors  >= thr_global).astype(int)

    train_metrics_global = { "threshold": float(thr_global), **metrics_from_preds(train_errors, y_train_all, y_hat_train_global) }
    test_metrics_global  = { "threshold": float(thr_global), **metrics_from_preds(test_errors,  y_test,      y_hat_test_global) }

    df_tr = meta_train[["source"]].copy()
    df_tr["error"] = train_errors
    df_tr["y"] = y_train_all

    df_te = meta_test[["source"]].copy()
    df_te["error"] = test_errors
    df_te["y"] = y_test

    thr_src = {}
    med_train_norm = {}
    for src, g in df_tr.groupby("source"):
        g_norm = g[g["y"] == 0]["error"]
        if len(g_norm) >= 10:
            thr_src[src] = float(np.percentile(g_norm.values, PERCENTILE))
            med_train_norm[src] = float(np.median(g_norm.values))
        elif len(g) >= 10:
            thr_src[src] = float(np.percentile(g["error"].values, PERCENTILE)) 
            med_train_norm[src] = float(np.median(g["error"].values))
        else:
            thr_src[src] = float(thr_global)
            med_train_norm[src] = float(thr_global)


    y_hat_train_src = (df_tr["error"].values >= np.array([thr_src.get(s, thr_global) for s in df_tr["source"].values])).astype(int)
    y_hat_test_src  = (df_te["error"].values >= np.array([thr_src.get(s, thr_global) for s in df_te["source"].values])).astype(int)

    train_metrics_src = metrics_from_preds(train_errors, y_train_all, y_hat_train_src)
    test_metrics_src  = metrics_from_preds(test_errors,  y_test,      y_hat_test_src)

    med_test_all = {}
    for src, g in df_te.groupby("source"):
        med_test_all[src] = float(np.median(g["error"].values))

    thr_src_aligned = {}
    for src, base in thr_src.items():
        m_tr = med_train_norm.get(src, np.nan)
        m_te = med_test_all.get(src, np.nan)
        if np.isfinite(m_tr) and np.isfinite(m_te):
            shift = m_te - m_tr
            thr_src_aligned[src] = float(base + shift)
        else:
            thr_src_aligned[src] = float(thr_global)

    y_hat_train_src_aligned = (df_tr["error"].values >= np.array([thr_src_aligned.get(s, thr_global) for s in df_tr["source"].values])).astype(int)
    y_hat_test_src_aligned  = (df_te["error"].values >= np.array([thr_src_aligned.get(s, thr_global) for s in df_te["source"].values])).astype(int)

    train_metrics_src_aligned = metrics_from_preds(train_errors, y_train_all, y_hat_train_src_aligned)
    test_metrics_src_aligned  = metrics_from_preds(test_errors,  y_test,      y_hat_test_src_aligned)

    pd.DataFrame({
        "source": meta_train["source"],
        "error": train_errors,
        "y": y_train_all,
        "y_hat": y_hat_train_global,          
        "y_hat_src": y_hat_train_src,          
        "y_hat_src_aligned": y_hat_train_src_aligned  
    }).to_csv(out_dir / "train_scores.csv", index=False)

    pd.DataFrame({
        "source": meta_test["source"],
        "error": test_errors,
        "y": y_test,
        "y_hat": y_hat_test_global,           
        "y_hat_src": y_hat_test_src,           
        "y_hat_src_aligned": y_hat_test_src_aligned  
    }).to_csv(out_dir / "test_scores.csv", index=False)

    with open(out_dir / "per_source_thresholds.json", "w", encoding="utf-8") as f:
        json.dump({
            "percentile": PERCENTILE,
            "global": float(thr_global),
            "per_source_raw": {k: float(v) for k, v in thr_src.items()},
            "per_source_aligned_median_shift": {k: float(v) for k, v in thr_src_aligned.items()}
        }, f, indent=2, ensure_ascii=False)

    summary = {
        "input_shape": list(X_train_all.shape[1:]),
        "n_train": int(X_train_all.shape[0]),
        "n_test": int(X_test.shape[0]),
        "train_normals": int((y_train_all == 0).sum()),
        "used_all_for_training": bool(use_all_for_training),
        "threshold_global": float(thr_global),
        "threshold_info_global": thr_info,
        "train_metrics_global": train_metrics_global,
        "test_metrics_global": test_metrics_global,
        "train_metrics_per_source_raw": train_metrics_src,
        "test_metrics_per_source_raw": test_metrics_src,
        "train_metrics_per_source_aligned": train_metrics_src_aligned,
        "test_metrics_per_source_aligned": test_metrics_src_aligned,
        "n_sources": int(meta_train["source"].nunique())
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n==== RESULTS (GLOBAL) ====")
    print(json.dumps(train_metrics_global, indent=2))
    print(json.dumps(test_metrics_global, indent=2))
    print("\n==== RESULTS (PER-SOURCE RAW) ====")
    print(json.dumps(train_metrics_src, indent=2))
    print(json.dumps(test_metrics_src, indent=2))
    print("\n==== RESULTS (PER-SOURCE ALIGNED) ====")
    print(json.dumps(train_metrics_src_aligned, indent=2))
    print(json.dumps(test_metrics_src_aligned, indent=2))
    print(f"\nSaved to: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
