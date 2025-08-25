import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_fscore_support, confusion_matrix,
    roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt


ARTIFACT_DIR = r"C:\Users\aqua\Desktop\projects\timeseries_anomaly_detection\artifacts"
AE_SUBDIR    = "ae_results"

base   = Path(ARTIFACT_DIR)
ae_dir = base / AE_SUBDIR
viz    = ae_dir / "viz"
viz.mkdir(parents=True, exist_ok=True)


scores = pd.read_csv(ae_dir / "test_scores.csv")  
meta   = pd.read_csv(base / "test" / "meta.csv")


used_col = None
for col in ["y_hat_src_aligned", "y_hat_src", "y_hat"]:
    if col in scores.columns:
        scores["y_hat_used"] = scores[col].astype(int)
        scores["pred_kind"] = col
        used_col = col
        break
if used_col is None:
    raise ValueError("No prediction column found in test_scores.csv")

scores["y"] = scores["y"].astype(int)
scores["source"] = scores["source"].astype(str)


if len(meta) == len(scores):
    scores["t_start"] = meta["t_start"]
    scores["t_end"]   = meta["t_end"]
    scores["rate"]    = meta["rate"]

y_true  = scores["y"].to_numpy()
y_hat   = scores["y_hat_used"].to_numpy()
errors  = scores["error"].to_numpy()

auroc = roc_auc_score(y_true, errors) if len(np.unique(y_true)) > 1 else float("nan")
auprc = average_precision_score(y_true, errors) if len(np.unique(y_true)) > 1 else float("nan")
prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_hat, average="binary", zero_division=0)
tn, fp, fn, tp = confusion_matrix(y_true, y_hat).ravel()
ppr = float(y_hat.mean())

overview = {
    "pred_kind": used_col,
    "AUROC": float(auroc),
    "AUPRC": float(auprc),
    "precision": float(prec),
    "recall": float(rec),
    "f1": float(f1),
    "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    "predicted_positive_rate": ppr,
    "n_test": int(len(scores))
}
with open(viz / "test_overview.json", "w", encoding="utf-8") as f:
    json.dump(overview, f, indent=2, ensure_ascii=False)

print("[TEST OVERVIEW]")
print(json.dumps(overview, indent=2))


rows = []
for src, g in scores.groupby("source"):
    yt = g["y"].to_numpy()
    yp = g["y_hat_used"].to_numpy()
    pr, rc, f1s, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yt, yp).ravel()
    rows.append({
        "source": src,
        "n": int(len(g)),
        "support_pos": int((yt==1).sum()),
        "support_neg": int((yt==0).sum()),
        "precision": float(pr),
        "recall": float(rc),
        "f1": float(f1s),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "pred_pos_rate": float(yp.mean())
    })
per_source = pd.DataFrame(rows).sort_values(["f1","precision","recall"], ascending=[False, False, False])
per_source.to_csv(viz / "test_per_source_metrics.csv", index=False)

topN = 200
top_anoms = scores[scores["y_hat_used"] == 1].copy()
top_anoms = top_anoms.sort_values("error", ascending=False).head(topN)
top_anoms[["source","t_start","t_end","rate","error","y","y_hat_used"]].to_csv(viz / "test_top_anomalies.csv", index=False)


fpr, tpr, _ = roc_curve(y_true, errors)
plt.figure()
plt.plot(fpr, tpr)
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("Test ROC")
plt.savefig(viz / "test_roc.png", dpi=150, bbox_inches="tight")
plt.close()

prec_curve, rec_curve, _ = precision_recall_curve(y_true, errors)
plt.figure()
plt.plot(rec_curve, prec_curve)
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Test Precision-Recall")
plt.savefig(viz / "test_pr.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure()
plt.hist(errors[y_true==0], bins=100, alpha=0.5, density=True, label="normal")
plt.hist(errors[y_true==1], bins=100, alpha=0.5, density=True, label="anomaly")
plt.xlabel("reconstruction error"); plt.ylabel("density"); plt.title("Error distribution (test)")
plt.legend()
plt.savefig(viz / "test_error_hist.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"\nSaved testing artifacts to: {viz}")
print(" - test_overview.json")
print(" - test_per_source_metrics.csv")
print(" - test_top_anomalies.csv")
print(" - test_roc.png, test_pr.png, test_error_hist.png")
