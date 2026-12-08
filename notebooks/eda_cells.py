# %% [markdown]
# # Exploratory Data Analysis - Enterprise AI Customer Intelligence
# Uses the cleaned tables from the Module 1 ingestion pipeline (`python -m src.ingestion.pipeline`).

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA, CHARTS = ROOT / "data" / "processed", ROOT / "reports" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
cust = pd.read_csv(DATA / "customer_features.csv", parse_dates=["signup_date"])
orders = pd.read_csv(DATA / "orders_clean.csv", parse_dates=["order_date"])
tickets = pd.read_json(DATA / "tickets_clean.json")
print("customers", cust.shape, "| orders", orders.shape, "| tickets", tickets.shape)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / name, dpi=120)
    plt.show()

# %% [markdown]
# ## Summary statistics and remaining missing values

# %%
print(cust.describe().round(1).T.to_string())
print("\nMissing values:\n", cust.isna().sum()[lambda s: s > 0].to_string())

# %% [markdown]
# ## Numerical aggregations

# %%
known = orders[orders["customer_id"].isin(cust["customer_id"])].merge(
    cust[["customer_id", "region"]], on="customer_id")
monthly = known.groupby("order_month")["revenue_inr"].sum()
by_region = known.groupby("region")["revenue_inr"].sum().sort_values(ascending=False)
by_product = known.groupby("product")["revenue_inr"].sum().sort_values()
churn_contract = cust.groupby("contract_type")["churn"].mean().sort_values()
calls_bucket = pd.cut(cust["support_calls"], [-1, 1, 3, 100], labels=["0-1", "2-3", "4+"])
churn_calls = cust.groupby(calls_bucket, observed=True)["churn"].mean()
tenure_churn = cust.groupby("churn")["tenure_months"].mean()
print(by_region.round(0).to_string(), "\n\n", churn_contract.round(3).to_string(), "\n\n", churn_calls.round(3).to_string())

# %% Chart 1 - line
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(monthly.index, monthly.values / 1e6, marker="o")
ax.set_title("Monthly revenue from known customers (Jan 2025 - Nov 2026)")
ax.set_xlabel("Month")
ax.set_ylabel("Revenue (INR million)")
ax.tick_params(axis="x", rotation=60)
ax.grid(alpha=.3)
save(fig, "01_monthly_revenue_line.png")

# %% Chart 2 - bar
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(by_region.index, by_region.values / 1e6, color="#3b82f6")
ax.set_title("Total revenue by region")
ax.set_xlabel("Region")
ax.set_ylabel("Revenue (INR million)")
for i, v in enumerate(by_region.values / 1e6):
    ax.text(i, v, f"{v:.0f}", ha="center", va="bottom")
save(fig, "02_revenue_by_region_bar.png")

# %% Chart 3 - histogram
fig, ax = plt.subplots(figsize=(8, 4))
bins = np.logspace(np.log10(800), np.log10(120000), 40)
for flag, label, color in [(0, "Retained", "#22c55e"), (1, "Churned", "#ef4444")]:
    ax.hist(cust.loc[cust["churn"] == flag, "monthly_charges"].dropna(), bins=bins, alpha=.6, label=label, color=color)
ax.set_xscale("log")
ax.set_title("Distribution of monthly charges (log scale)")
ax.set_xlabel("Monthly charges (INR, log scale)")
ax.set_ylabel("Number of customers")
ax.legend()
save(fig, "03_monthly_charges_histogram.png")

# %% Chart 4 - scatter
sample = cust.dropna(subset=["tenure_months", "monthly_charges"]).sample(800, random_state=0)
fig, ax = plt.subplots(figsize=(8, 5))
for flag, label, color in [(0, "Retained", "#22c55e"), (1, "Churned", "#ef4444")]:
    s = sample[sample["churn"] == flag]
    ax.scatter(s["tenure_months"], s["monthly_charges"], s=12, alpha=.6, label=label, color=color)
ax.set_yscale("log")
ax.set_title("Tenure vs monthly charges (800-customer sample)")
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Monthly charges (INR, log scale)")
ax.legend()
save(fig, "04_tenure_vs_charges_scatter.png")

# %% Chart 5 - bar
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(churn_contract.index, churn_contract.values * 100, color=["#22c55e", "#f59e0b", "#ef4444"])
ax.set_title("Churn rate by contract type")
ax.set_xlabel("Contract type")
ax.set_ylabel("Churn rate (%)")
for i, v in enumerate(churn_contract.values * 100):
    ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom")
save(fig, "05_churn_by_contract_bar.png")

# %% Chart 6 - stacked bar
ct = pd.crosstab(tickets["category"], tickets["sentiment"])[["negative", "neutral", "positive"]]
ax = ct.plot(kind="bar", stacked=True, figsize=(8, 4), color=["#ef4444", "#94a3b8", "#22c55e"])
ax.set_title("Support tickets by category and sentiment")
ax.set_xlabel("Category")
ax.set_ylabel("Number of tickets")
ax.tick_params(axis="x", rotation=0)
save(ax.get_figure(), "06_tickets_by_category_stacked_bar.png")

# %% [markdown]
# ## Exploratory summary report (written to reports/eda_summary.md)

# %%
log = (ROOT / "reports" / "ingestion_log.txt").read_text(encoding="utf-8").splitlines()
lines = ["# EDA Summary Report", "",
         "## Data", f"- Customers: {len(cust)} after removing duplicates",
         f"- Orders: {len(orders)} ({len(known)} from customers in the CRM)", f"- Support tickets: {len(tickets)}", "",
         "## Data quality steps (from the ingestion pipeline)", *[f"- {x}" for x in log], "",
         "## Key findings",
         f"- Overall churn rate is {cust['churn'].mean():.1%}.",
         "- Churn by contract: " + ", ".join(f"{k} {v:.1%}" for k, v in churn_contract.items())
         + ". Monthly contracts churn the most.",
         f"- Churned customers average {tenure_churn[1]:.1f} months of tenure vs {tenure_churn[0]:.1f} for retained ones.",
         "- Churn by support calls: " + ", ".join(f"{k} calls {v:.1%}" for k, v in churn_calls.items()) + ".",
         f"- Revenue from known customers: INR {known['revenue_inr'].sum() / 1e6:.1f} million; "
         f"top region {by_region.idxmax()}; top product {by_product.idxmax()}.",
         f"- Most common ticket category: {tickets['category'].value_counts().idxmax()}; "
         f"{(tickets['sentiment'] == 'negative').mean():.0%} of tickets are negative.", "",
         "## Charts", *[f"![{p.stem}](charts/{p.name})" for p in sorted(CHARTS.glob("*.png"))], "",
         "## Implications for modelling",
         "- Contract type, tenure and support calls look like strong churn predictors (Module 2).",
         "- Monthly charges are heavily skewed, so a log feature is worth testing.",
         "- Numeric gaps stay as NaN and are imputed inside the Scikit-learn Pipeline to avoid leakage."]
(ROOT / "reports" / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:30]))