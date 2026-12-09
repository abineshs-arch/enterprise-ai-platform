"""Module 2c - behavioural customer segmentation with K-Means.
Elbow method (inertia, k=2..10) + silhouette score; k is chosen by the best silhouette in 3..8
(2 groups is too coarse for marketing). Churn is NOT a clustering input - it is only used
afterwards to describe each segment."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.ml.features import CHARTS, MODELS, REPORTS, load_data

FEATURES = ["tenure_months", "monthly_charges", "support_calls", "revenue_2025", "orders_2025", "ticket_count"]


def prep():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                     ("scale", StandardScaler())])


def main():
    df = load_data()
    X = df[FEATURES]
    Z = prep().fit_transform(X)
    ks, inertia, silhouette = list(range(2, 11)), [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        inertia.append(round(float(km.inertia_), 1))
        silhouette.append(round(float(silhouette_score(Z, km.labels_)), 4))
        print(f"k={k:<2}  inertia {km.inertia_:>9,.1f}  silhouette {silhouette[-1]:.4f}")
    best_k = max(range(3, 9), key=lambda k: silhouette[ks.index(k)])

    model = Pipeline([("prep", prep()), ("kmeans", KMeans(n_clusters=best_k, n_init=10, random_state=42))])
    df["cluster"] = model.fit_predict(X)
    profile = df.groupby("cluster").agg(customers=("customer_id", "count"), tenure=("tenure_months", "mean"),
                                        monthly_charges=("monthly_charges", "median"),
                                        support_calls=("support_calls", "mean"),
                                        revenue_2025=("revenue_2025", "mean"),
                                        tickets=("ticket_count", "mean"), churn_rate=("churn", "mean")).round(2)
    print(f"\nChosen k = {best_k} (best silhouette in 3..8)\n", profile.to_string())

    joblib.dump(model, MODELS / "segmentation_model.joblib")
    df[["customer_id", "cluster"]].to_csv(REPORTS / "customer_segments.csv", index=False)
    (REPORTS / "segmentation_results.json").write_text(json.dumps(
        {"features": FEATURES, "k_range": ks, "inertia": inertia, "silhouette": silhouette, "chosen_k": best_k,
         "rule": "best silhouette for k in 3..8", "profile": profile.reset_index().to_dict(orient="records")},
        indent=2))

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(ks, inertia, "o-", color="#3b82f6", label="Inertia (elbow)")
    ax1.set_xlabel("Number of clusters k")
    ax1.set_ylabel("Inertia (within-cluster sum of squares)")
    ax2 = ax1.twinx()
    ax2.plot(ks, silhouette, "s--", color="#ef4444", label="Silhouette score")
    ax2.set_ylabel("Silhouette score")
    ax1.axvline(best_k, color="grey", linestyle=":", label=f"chosen k = {best_k}")
    ax1.set_title("K-Means: elbow method and silhouette score")
    fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.88))
    fig.tight_layout()
    fig.savefig(CHARTS / "10_kmeans_elbow_silhouette.png", dpi=120)

    fig, ax = plt.subplots(figsize=(8, 5))
    for c in sorted(df["cluster"].unique()):
        s = df[df["cluster"] == c]
        ax.scatter(s["tenure_months"], s["monthly_charges"], s=10, alpha=.6,
                   label=f"Cluster {c} (churn {profile.loc[c, 'churn_rate']:.0%})")
    ax.set_yscale("log")
    ax.set_title(f"Customer segments (k = {best_k})")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Monthly charges (INR, log)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "11_customer_segments_scatter.png", dpi=120)
    print("\nSaved models/segmentation_model.joblib, reports/segmentation_results.json, charts/10 + 11")


if __name__ == "__main__":
    main()