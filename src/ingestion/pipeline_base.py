"""Pipeline part 1: load -> clean -> enrich (REST API)."""
from pathlib import Path

from src.ingestion.clean import DataCleaner
from src.ingestion.enrich import ExchangeRateClient
from src.ingestion.loaders import get_loader

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT, REPORTS = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "reports"


class PipelineBase:
    def __init__(self, rate_client=None):
        self.rate_client = rate_client
        self.log = []

    def load(self):
        self.raw = {"customers": get_loader(RAW / "customers.csv").load(),
                    "orders": get_loader(RAW / "sales.xlsx", sheet="orders").load(),
                    "products": get_loader(RAW / "sales.xlsx", sheet="products").load(),
                    "employees": get_loader(RAW / "employees.json").load(),
                    "tickets": get_loader(RAW / "support_tickets.json").load()}
        for k, v in self.raw.items():
            self.log.append(f"loaded {k}: {len(v)} rows x {v.shape[1]} cols")
        return self

    def clean(self):
        c = (DataCleaner(self.raw["customers"], "customers").drop_duplicates(["customer_id"])
             .parse_dates("signup_date", ["%Y-%m-%d", "%d/%m/%Y"]).to_numeric("monthly_charges")
             .fill_missing("region", "Unknown").fill_missing("account_manager", "Unassigned"))
        o = (DataCleaner(self.raw["orders"], "orders").drop_duplicates(["order_id"])
             .parse_dates("order_date", ["%Y-%m-%d"]).to_numeric("quantity").fill_missing("discount_pct", 0.0))
        e = (DataCleaner(self.raw["employees"], "employees").drop_duplicates(["emp_id"])
             .parse_dates("hire_date", ["%Y-%m-%d"]))
        t = (DataCleaner(self.raw["tickets"], "tickets").drop_duplicates(["ticket_id"])
             .parse_dates("created_at", ["%Y-%m-%d %H:%M", "%d-%m-%Y"]).strip_text("text")
             .fill_missing("priority", "unknown"))
        for cleaner in (c, o, e, t):
            self.log += cleaner.log
        self.customers, self.orders, self.employees, self.tickets = c.df, o.df, e.df, t.df
        self.products = self.raw["products"]
        self.log.append(f"customers: numeric gaps kept for leakage-free imputation in Module 2: {c.missing_report()}")
        return self

    def enrich(self):
        client = self.rate_client or ExchangeRateClient()
        self.log.append(f"exchange rates: {client.status}")
        o = self.orders
        o["unit_price_inr"] = [round(client.to_inr(p, cur), 2) for p, cur in zip(o["unit_price"], o["currency"])]
        o["revenue_inr"] = (o["quantity"] * o["unit_price_inr"] * (1 - o["discount_pct"] / 100)).round(2)
        o["order_month"] = o["order_date"].dt.to_period("M").astype(str)
        o["year"] = o["order_date"].dt.year
        self.orders = o.merge(self.products[["product", "category"]], on="product", how="left")
        return self