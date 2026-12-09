"""Module 2b - churn prediction: Logistic Regression, Decision Tree, Random Forest, XGBoost.
Each is tuned with Grid/RandomizedSearchCV (5-fold stratified CV on the training split only),
handles class imbalance with class weights, and is evaluated on the test set with F1, ROC-AUC,
precision, recall and a confusion matrix. The best model is picked by CV ROC-AUC."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.ml.features import (BASE_NUMERIC, CHARGE_FEATURES, CHARTS, DATE_FEATURES, MODELS, RAW_INPUTS, REPORTS,
                             check_no_leakage, load_data, make_pipeline)

NUMERIC = BASE_NUMERIC + DATE_FEATURES + CHARGE_FEATURES


def candidates(pos_weight):
    return {
        "LogisticRegression": ("linear", LogisticRegression(max_iter=3000, class_weight="balanced"),
                               {"C": [0.01, 0.1, 1, 10]}, None),
        "DecisionTree": ("tree", DecisionTreeClassifier(class_weight="balanced", random_state=42),
                         {"max_depth": [3, 5, 7, None], "min_samples_leaf": [1, 10, 30]}, None),
        "RandomForest": ("tree", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1),
                         {"n_estimators": [200, 400], "max_depth": [None, 6, 10], "min_samples_leaf": [1, 5, 10],
                          "max_features": ["sqrt", 0.5]}, 10),
        "XGBoost": ("tree", XGBClassifier(scale_pos_weight=pos_weight, eval_metric="logloss", random_state=42,
                                          n_jobs=1),
                    {"n_estimators": [200, 400], "max_depth": [3, 4, 6], "learning_rate": [0.03, 0.1],
                     "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]}, 12),
    }


def main():
    df = load_data()
    X, y = df[RAW_INPUTS], df["churn"]
    check_no_leakage(X.columns, "churn")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    pos_weight = round((y_tr == 0).sum() / (y_tr == 1).sum(), 2)
    results, fitted = {}, {}
    for name, (kind, est, grid, n_iter) in candidates(pos_weight).items():
        pipe, params = make_pipeline(est, NUMERIC, kind), {f"model__{k}": v for k, v in grid.items()}
        search = (RandomizedSearchCV(pipe, params, n_iter=n_iter, cv=cv, scoring="roc_auc", n_jobs=-1, random_state=42)
                  if n_iter else GridSearchCV(pipe, params, cv=cv, scoring="roc_auc", n_jobs=-1))
        search.fit(X_tr, y_tr)
        proba = search.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {"search": type(search).__name__, "cv_roc_auc": round(search.best_score_, 4),
                         "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
                         "test_roc_auc": round(roc_auc_score(y_te, proba), 4), "test_f1": round(f1_score(y_te, pred), 4),
                         "test_precision": round(precision_score(y_te, pred), 4),
                         "test_recall": round(recall_score(y_te, pred), 4),
                         "test_accuracy": round(accuracy_score(y_te, pred), 4),
                         "confusion_matrix": confusion_matrix(y_te, pred).tolist()}
        fitted[name] = (search.best_estimator_, pred, proba)
        r = results[name]
        print(f"{name:<18} CV AUC {r['cv_roc_auc']:.3f} | test AUC {r['test_roc_auc']:.3f}  F1 {r['test_f1']:.3f}  "
              f"P {r['test_precision']:.3f}  R {r['test_recall']:.3f}  CM {r['confusion_matrix']}")

    best = max(results, key=lambda n: results[n]["cv_roc_auc"])
    joblib.dump(fitted[best][0], MODELS / "churn_model.joblib")
    (REPORTS / "churn_results.json").write_text(json.dumps(
        {"train_rows": len(X_tr), "test_rows": len(X_te), "churn_rate_train": round(float(y_tr.mean()), 4),
         "scale_pos_weight": pos_weight, "best_model": best, "selected_by": "5-fold stratified CV ROC-AUC",
         "models": results}, indent=2))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for ax, (name, (_, pred, _)) in zip(axes, fitted.items()):
        ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["Stay", "Churn"], ax=ax,
                                                colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\nF1 {results[name]['test_f1']:.3f}")
    fig.suptitle("Churn models - confusion matrices on the test set")
    fig.tight_layout()
    fig.savefig(CHARTS / "08_churn_confusion_matrices.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (_, _, proba) in fitted.items():
        RocCurveDisplay.from_predictions(y_te, proba, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="random")
    ax.set_title("Churn models - ROC curves (test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(CHARTS / "09_churn_roc_curves.png", dpi=120)
    print(f"\nBest by CV AUC: {best} -> models/churn_model.joblib, reports/churn_results.json, charts/08 + 09")


if __name__ == "__main__":
    main()