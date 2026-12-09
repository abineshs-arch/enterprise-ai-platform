"""Module 2a - revenue estimation: predict each customer's monthly revenue (monthly_charges).
Compares LinearRegression, Ridge and Lasso (tuned with GridSearchCV, 5-fold CV on the training split),
with and without a log-transformed target. The best model is picked by CV score, not test score."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

from src.ml.features import (BASE_NUMERIC, CATEGORICAL, CHARTS, DATE_FEATURES, MODELS, ORDINAL, REPORTS,
                             check_no_leakage, load_data, make_pipeline)

TARGET = "monthly_charges"
INPUTS = CATEGORICAL + ORDINAL + BASE_NUMERIC + ["signup_date"]      # no charge columns -> no leakage
NUMERIC = BASE_NUMERIC + DATE_FEATURES
CANDIDATES = {                                                        # name: (estimator, grid, log target?)
    "Linear (raw target)": (LinearRegression(), {}, False),
    "Linear (log target)": (LinearRegression(), {}, True),
    "Ridge (log target)": (Ridge(), {"alpha": [0.01, 0.1, 1, 10, 100]}, True),
    "Lasso (log target)": (Lasso(max_iter=20000), {"alpha": [0.0001, 0.001, 0.01, 0.1]}, True),
}


def main():
    df = load_data().dropna(subset=[TARGET])              # a target cannot be imputed
    X, y = df[INPUTS], df[TARGET]
    check_no_leakage(X.columns, TARGET)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, random_state=42)
    cv = KFold(5, shuffle=True, random_state=42)
    results, fitted = {}, {}
    for name, (est, grid, log_target) in CANDIDATES.items():
        model = TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=np.expm1) if log_target else est
        prefix = "model__regressor__" if log_target else "model__"
        search = GridSearchCV(make_pipeline(model, NUMERIC, "linear"), {prefix + k: v for k, v in grid.items()},
                              cv=cv, scoring="r2", n_jobs=-1)
        search.fit(X_tr, y_tr)
        pred = search.predict(X_te)
        r = {"cv_r2": round(search.best_score_, 4),
             "best_params": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
             "test_r2": round(r2_score(y_te, pred), 4),
             "test_rmse": round(mean_squared_error(y_te, pred) ** .5, 1),
             "test_mae": round(mean_absolute_error(y_te, pred), 1)}
        if name.startswith("Lasso"):
            coef = search.best_estimator_.named_steps["model"].regressor_.coef_
            r["lasso_zero_coefficients"] = f"{int((coef == 0).sum())} of {len(coef)}"
        results[name], fitted[name] = r, (search.best_estimator_, pred)
        print(f"{name:<22} CV R2 {r['cv_r2']:.3f} | test R2 {r['test_r2']:.3f}  RMSE {r['test_rmse']:>8,.0f}  "
              f"MAE {r['test_mae']:>7,.0f}  {r['best_params']}")

    best = max(results, key=lambda n: results[n]["cv_r2"])
    joblib.dump(fitted[best][0], MODELS / "revenue_model.joblib")
    (REPORTS / "revenue_results.json").write_text(json.dumps(
        {"target": TARGET, "train_rows": len(X_tr), "test_rows": len(X_te), "best_model": best,
         "selected_by": "5-fold cross-validated R2 on the training split", "models": results}, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    names = list(results)
    axes[0].bar(names, [results[n]["test_r2"] for n in names], color="#3b82f6")
    axes[0].set_title("Revenue models - test R2 (higher is better)")
    axes[0].set_ylabel("R2 on test set")
    axes[0].tick_params(axis="x", rotation=20)
    pred = fitted[best][1]
    axes[1].scatter(y_te, pred, s=10, alpha=.5)
    lims = [min(y_te.min(), pred.min()), max(y_te.max(), pred.max())]
    axes[1].plot(lims, lims, "r--", label="perfect prediction")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title(f"{best}: predicted vs actual")
    axes[1].set_xlabel("Actual monthly revenue (INR, log)")
    axes[1].set_ylabel("Predicted (INR, log)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "07_revenue_models.png", dpi=120)
    print(f"\nBest by CV: {best} -> models/revenue_model.joblib, reports/revenue_results.json, charts/07")


if __name__ == "__main__":
    main()