"""Generate realistic, deliberately messy raw data (seed 42, repeatable):
customers.csv, sales.xlsx (orders + products sheets), employees.json.
Mess on purpose: missing values, duplicate rows, mixed date formats, numbers stored as text."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
rng = np.random.default_rng(42)
FIRST = ["Arun", "Priya", "Karthik", "Divya", "Rahul", "Sneha", "Vijay", "Meena",
         "Suresh", "Anjali", "Ravi", "Kavya", "Manoj", "Lakshmi", "Arjun", "Deepa"]
LAST = ["Kumar", "Raman", "Sharma", "Iyer", "Reddy", "Nair", "Mehta", "Patel", "Singh", "Das"]
REGIONS = ["North", "South", "East", "West"]
PRODUCTS = {"CRM Suite": ("Software", 45000), "Analytics Pro": ("Software", 28000),
            "Support Desk": ("Service", 12000), "Cloud Storage": ("Infrastructure", 6000),
            "Training Pack": ("Service", 15000)}


def names(n):
    return [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(n)]


def make_employees(n=120):
    hire = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3800, n), unit="D")
    rows = []
    for i, (name, d) in enumerate(zip(names(n), hire), 1):
        rating = round(float(rng.normal(3.6, 0.6)), 1) if rng.random() > 0.05 else None
        rows.append({"emp_id": f"E{i:03d}", "name": name,
                     "department": str(rng.choice(["Sales", "Support", "Success"], p=[.5, .3, .2])),
                     "region": str(rng.choice(REGIONS)), "hire_date": d.strftime("%Y-%m-%d"), "rating": rating})
    return rows


def make_customers(emp_ids, n=2000):
    tenure = rng.integers(1, 72, n)
    contract = rng.choice(["Monthly", "Annual", "Two-year"], n, p=[.5, .3, .2])
    segment = rng.choice(["SMB", "Mid-Market", "Enterprise"], n, p=[.55, .3, .15])
    base = np.select([segment == "SMB", segment == "Mid-Market"], [2500, 9000], 30000)
    charges = np.round(base * rng.lognormal(0, .35, n), 0)
    calls = rng.poisson(1.5, n) + (contract == "Monthly") * rng.poisson(1, n)
    signup = pd.Timestamp("2026-11-30") - pd.to_timedelta(tenure * 30 + rng.integers(0, 30, n), unit="D")
    logit = (-1.2 + 1.3 * (contract == "Monthly") - .8 * (contract == "Two-year") - .035 * tenure
             + .35 * calls + .25 * np.log(charges / base))
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    nm = names(n)
    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n + 1)], "name": nm,
        "email": [f"{x.lower().replace(' ', '.')}{i}@example.com" for i, x in enumerate(nm, 1)],
        "region": rng.choice(REGIONS, n), "segment": segment, "contract_type": contract,
        "payment_method": rng.choice(["UPI", "Card", "Bank Transfer", "Cheque"], n, p=[.4, .3, .25, .05]),
        "signup_date": [d.strftime("%Y-%m-%d") if rng.random() < .7 else d.strftime("%d/%m/%Y") for d in signup],
        "tenure_months": tenure.astype(float), "monthly_charges": charges.astype(object),
        "support_calls": calls, "account_manager": rng.choice(emp_ids, n), "churn": churn})
    text_rows = rng.random(n) < .10                      # numbers stored as text, e.g. "Rs 2,500"
    df.loc[text_rows, "monthly_charges"] = [f"Rs {v:,.0f}" for v in charges[text_rows]]
    for col, frac in [("region", .05), ("tenure_months", .03), ("monthly_charges", .03), ("account_manager", .04)]:
        df.loc[rng.random(n) < frac, col] = None
    return pd.concat([df, df.sample(40, random_state=1)], ignore_index=True)   # 40 duplicate rows


def make_orders(cust_ids, n=9000):
    prod = rng.choice(list(PRODUCTS), n)
    currency = rng.choice(["INR", "USD", "EUR"], n, p=[.8, .15, .05])
    to_cur = {"INR": 1, "USD": 1 / 84, "EUR": 1 / 91}     # approximate, only to create foreign prices
    price_inr = np.array([PRODUCTS[p][1] for p in prod]) * rng.uniform(.9, 1.1, n)
    unknown = [f"C9{i:04d}" for i in range(60)]          # customers missing from the CRM -> outer join demo
    df = pd.DataFrame({
        "order_id": [f"O{i:06d}" for i in range(1, n + 1)],
        "customer_id": rng.choice(cust_ids + unknown, n),
        "order_date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 699, n), unit="D"),
        "product": prod, "quantity": rng.integers(1, 6, n).astype(object),
        "unit_price": np.round(price_inr * np.array([to_cur[c] for c in currency]), 2),
        "currency": currency, "discount_pct": rng.choice([0, 5, 10, 15], n).astype(float)})
    df.loc[rng.random(n) < .04, "quantity"] = "two"       # bad type
    df.loc[rng.random(n) < .05, "discount_pct"] = None
    return pd.concat([df, df.sample(60, random_state=2)], ignore_index=True)   # 60 duplicate rows


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    emps = make_employees()
    (RAW / "employees.json").write_text(json.dumps(emps, indent=1), encoding="utf-8")
    sales_ids = [e["emp_id"] for e in emps if e["department"] == "Sales"]
    cust = make_customers(sales_ids)
    cust.to_csv(RAW / "customers.csv", index=False)
    orders = make_orders(cust["customer_id"].drop_duplicates().tolist())
    products = pd.DataFrame([{"product": p, "category": c, "list_price_inr": v} for p, (c, v) in PRODUCTS.items()])
    with pd.ExcelWriter(RAW / "sales.xlsx") as xw:
        orders.to_excel(xw, sheet_name="orders", index=False)
        products.to_excel(xw, sheet_name="products", index=False)
    print(f"employees.json: {len(emps)} rows")
    print(f"customers.csv : {len(cust)} rows, churn rate {cust['churn'].mean():.1%}")
    print(f"sales.xlsx    : {len(orders)} orders, {len(products)} products")


if __name__ == "__main__":
    main()