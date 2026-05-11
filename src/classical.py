"""
classical.py — Train Perceptron, Logistic Regression, SVM on preprocessed features.

USAGE:
    python classical.py --features features.npz --output results_classical.npz

Expects .npz from preprocess.py with X_pixel_*, X_fft_*, y_* arrays.
"""

import argparse
import time
import numpy as np
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def evaluate(name: str, model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate model and print metrics. Returns dict of results."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-score:  {f1:.4f}")
    print(f"  Confusion matrix:")
    print(f"    TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
    print(f"    FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "cm": cm}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=str, default="features.npz")
    parser.add_argument("--output", type=str, default="results_classical.npz")
    args = parser.parse_args()

    print("Loading features...")
    data = np.load(args.features)
    X_pixel_train = data["X_pixel_train"]
    X_pixel_val = data["X_pixel_val"]
    X_pixel_test = data["X_pixel_test"]
    X_fft_train = data["X_fft_train"]
    X_fft_val = data["X_fft_val"]
    X_fft_test = data["X_fft_test"]
    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    print(f"  Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")

    # --- Scale features ---
    print("\nScaling features...")
    pixel_scaler = StandardScaler()
    X_pixel_train_s = pixel_scaler.fit_transform(X_pixel_train)
    X_pixel_val_s = pixel_scaler.transform(X_pixel_val)
    X_pixel_test_s = pixel_scaler.transform(X_pixel_test)

    fft_scaler = StandardScaler()
    X_fft_train_s = fft_scaler.fit_transform(X_fft_train)
    X_fft_val_s = fft_scaler.transform(X_fft_val)
    X_fft_test_s = fft_scaler.transform(X_fft_test)

    results = {}

    # =============================================
    # 1) Linear Perceptron (raw pixel features)
    # =============================================
    print("\n[1/3] Training Linear Perceptron (pixel features)...")
    t0 = time.time()
    perceptron = Perceptron(max_iter=1000, random_state=42, tol=1e-3)
    perceptron.fit(X_pixel_train_s, y_train)
    t_perc = time.time() - t0
    print(f"  Train time: {t_perc:.1f}s")
    results["perceptron"] = evaluate("Linear Perceptron (pixels)", perceptron, X_pixel_test_s, y_test)
    results["perceptron"]["train_time"] = t_perc

    # =============================================
    # 2) Logistic Regression (FFT features)
    #    Tune C on validation set
    # =============================================
    print("\n[2/3] Training Logistic Regression (FFT features)...")
    best_c, best_val_acc = None, 0
    for c in [0.01, 0.1, 1.0, 10.0]:
        lr = LogisticRegression(C=c, max_iter=2000, solver="lbfgs", random_state=42)
        lr.fit(X_fft_train_s, y_train)
        val_acc = accuracy_score(y_val, lr.predict(X_fft_val_s))
        print(f"  C={c:>5.2f} → val acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_c = c

    print(f"  Best C={best_c}")
    t0 = time.time()
    logreg = LogisticRegression(C=best_c, max_iter=2000, solver="lbfgs", random_state=42)
    logreg.fit(X_fft_train_s, y_train)
    t_lr = time.time() - t0
    print(f"  Train time: {t_lr:.1f}s")
    results["logreg"] = evaluate("Logistic Regression (FFT)", logreg, X_fft_test_s, y_test)
    results["logreg"]["train_time"] = t_lr
    results["logreg"]["best_C"] = best_c

    # =============================================
    # 3) SVM with RBF kernel (FFT features)
    #    Tune C and gamma on validation set
    # =============================================
    print("\n[3/3] Training SVM - RBF Kernel (FFT features)...")
    best_params, best_val_acc = None, 0
    for c in [1.0, 10.0, 100.0]:
        for gamma in ["scale", "auto"]:
            svm = SVC(C=c, kernel="rbf", gamma=gamma, random_state=42)
            svm.fit(X_fft_train_s, y_train)
            val_acc = accuracy_score(y_val, svm.predict(X_fft_val_s))
            print(f"  C={c:>5.1f}, gamma={gamma:<5s} → val acc={val_acc:.4f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = (c, gamma)

    print(f"  Best C={best_params[0]}, gamma={best_params[1]}")
    t0 = time.time()
    svm_best = SVC(C=best_params[0], kernel="rbf", gamma=best_params[1], random_state=42)
    svm_best.fit(X_fft_train_s, y_train)
    t_svm = time.time() - t0
    print(f"  Train time: {t_svm:.1f}s")
    results["svm"] = evaluate("SVM - RBF (FFT)", svm_best, X_fft_test_s, y_test)
    results["svm"]["train_time"] = t_svm
    results["svm"]["best_C"] = best_params[0]
    results["svm"]["best_gamma"] = best_params[1]

    # =============================================
    # Summary table
    # =============================================
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Model':<30s} {'Acc':>6s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s}")
    print(f"  {'-'*54}")
    for name, key in [("Perceptron (pixels)", "perceptron"),
                       ("Logistic Reg (FFT)", "logreg"),
                       ("SVM-RBF (FFT)", "svm")]:
        r = results[key]
        print(f"  {name:<30s} {r['accuracy']:>6.4f} {r['precision']:>6.4f} "
              f"{r['recall']:>6.4f} {r['f1']:>6.4f}")

    # Save results
    np.savez(args.output, **{f"{k}_{metric}": v for k, r in results.items()
                             for metric, v in r.items() if isinstance(v, (int, float, np.ndarray))})
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()