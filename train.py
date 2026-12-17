"""Train baselines and the CNN, then evaluate accuracy, calibration,
auto-tagging and robustness on the untouched test set."""
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.vision.data import CLASSES, load, train_val_split
from src.vision.evaluation import (coverage_curve, ece, fit_temperature, softmax,
                                   threshold_for_accuracy)
from src.vision.models import build_cnn, build_mlp, compile_model


def shifted(x, dx=3):
    return np.roll(x, dx, axis=2)


def perturbations(x, rng):
    return {
        "clean": x,
        "shifted 3 px": shifted(x),
        "darker (x0.7)": x * 0.7,
        "noise (sd 0.1)": np.clip(x + rng.normal(0, 0.1, x.shape).astype(np.float32), 0, 1),
        "mirrored": x[:, :, ::-1],
    }


def fit_keras(model, xtr, ytr, xva, yva, cfg):
    t = cfg["train"]
    steps = int(np.ceil(len(xtr) / t["batch_size"]))
    compile_model(model, t["learning_rate"], steps, t["epochs"])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=t["epochs"],
                                            restore_best_weights=True)
    t0 = time.time()
    hist = model.fit(xtr, ytr, validation_data=(xva, yva), epochs=t["epochs"],
                     batch_size=t["batch_size"], callbacks=[stop], verbose=2)
    return hist.history, time.time() - t0


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    tf.keras.utils.set_random_seed(cfg["data"]["random_state"])
    rng = np.random.default_rng(cfg["data"]["random_state"])
    d = load(cfg["data"]["dir"], cfg["data"]["base_url"])
    x = (d["x_train"].astype(np.float32) / 255.0)[..., None]
    xte = (d["x_test"].astype(np.float32) / 255.0)[..., None]
    yte = d["y_test"].astype(int)
    xtr, ytr, xva, yva = train_val_split(x, d["y_train"].astype(int), cfg["data"]["validation_size"],
                                         cfg["data"]["random_state"])
    print(f"train {len(xtr)}, validation {len(xva)}, test {len(xte)}")

    results = {}
    # 1. Baseline: logistic regression on raw pixels
    t0 = time.time()
    lr = LogisticRegression(max_iter=300, C=0.1)
    lr.fit(xtr.reshape(len(xtr), -1), ytr)
    p = lr.predict(xte.reshape(len(xte), -1))
    results["Logistic regression (pixels)"] = {
        "test_accuracy": float((p == yte).mean()), "macro_f1": float(f1_score(yte, p, average="macro")),
        "parameters": int(lr.coef_.size + lr.intercept_.size), "train_seconds": round(time.time() - t0)}
    print(results)

    # 2. MLP and 3. CNN
    histories = {}
    models = {"MLP (2 hidden layers)": build_mlp(),
              "CNN (augmented)": build_cnn(augment=cfg["train"]["augment"])}
    logits = {}
    for name, m in models.items():
        hist, secs = fit_keras(m, xtr, ytr, xva, yva, cfg)
        histories[name] = hist
        lt = m.predict(xte, verbose=0)
        logits[name] = (m.predict(xva, verbose=0), lt)
        p = lt.argmax(1)
        results[name] = {"test_accuracy": float((p == yte).mean()),
                         "macro_f1": float(f1_score(yte, p, average="macro")),
                         "parameters": int(m.count_params()), "train_seconds": round(secs)}
        print(name, results[name])

    cnn = models["CNN (augmented)"]
    cnn.save("cnn_fashion.keras")
    lv, lt = logits["CNN (augmented)"]
    pred = lt.argmax(1)

    comp = pd.DataFrame(results).T.reset_index().rename(columns={"index": "model"})
    comp["test_accuracy"] = comp["test_accuracy"].astype(float).round(4)
    comp["macro_f1"] = comp["macro_f1"].astype(float).round(4)
    comp.to_csv("reports/model_comparison.csv", index=False)

    # Per-class quality and the most confused pairs
    rep = classification_report(yte, pred, target_names=CLASSES, output_dict=True)
    per_class = pd.DataFrame(rep).T.loc[CLASSES, ["precision", "recall", "f1-score"]].round(4)
    per_class.to_csv("reports/per_class.csv")
    cm = confusion_matrix(yte, pred)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv("reports/confusion_matrix.csv")
    pairs = [(CLASSES[i], CLASSES[j], int(cm[i, j])) for i in range(10) for j in range(10) if i != j]
    pairs = sorted(pairs, key=lambda t: -t[2])[:6]
    pd.DataFrame(pairs, columns=["true", "predicted", "count"]).to_csv("reports/top_confusions.csv", index=False)

    # Calibration: temperature fitted on validation, checked on test
    T = fit_temperature(lv, yva)
    p_raw, p_cal = softmax(lt), softmax(lt, T)
    pv_cal = softmax(lv, T)

    # Auto-tagging: threshold chosen on validation, applied to test
    target = cfg["auto_tag"]["target_accuracy"]
    thr = threshold_for_accuracy(pv_cal, yva, target)
    conf = p_cal.max(1)
    auto = conf >= thr
    curve = pd.DataFrame(coverage_curve(p_cal, yte, [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995])).round(4)
    curve.to_csv("reports/auto_tag_curve.csv", index=False)

    # Robustness to everyday photo problems
    rob = []
    mlp = models["MLP (2 hidden layers)"]
    for pname, xp in perturbations(xte, rng).items():
        rob.append({"condition": pname,
                    "MLP": float((mlp.predict(xp, verbose=0).argmax(1) == yte).mean()),
                    "CNN": float((cnn.predict(xp, verbose=0).argmax(1) == yte).mean())})
    rob = pd.DataFrame(rob).round(4)
    rob.to_csv("reports/robustness.csv", index=False)
    print(rob.to_string(index=False))

    pd.DataFrame({k: pd.Series(v["val_accuracy"]) for k, v in histories.items()}).round(4) \
        .rename_axis("epoch").to_csv("reports/val_accuracy_by_epoch.csv")

    summary = {
        "test_images": int(len(yte)),
        "models": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                   for k, v in results.items()},
        "temperature": round(T, 3),
        "ece_before": round(ece(p_raw, yte), 4),
        "ece_after": round(ece(p_cal, yte), 4),
        "auto_tag": {"target_accuracy": target, "threshold": round(thr, 4),
                     "share_auto_tagged": round(float(auto.mean()), 4),
                     "accuracy_auto_tagged": round(float((pred[auto] == yte[auto]).mean()), 4),
                     "accuracy_sent_to_review": round(float((pred[~auto] == yte[~auto]).mean()), 4)},
        "weakest_class": per_class["f1-score"].idxmin(),
        "top_confusion": f"{pairs[0][0]} -> {pairs[0][1]} ({pairs[0][2]})",
    }
    json.dump(summary, open("reports/metrics.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
