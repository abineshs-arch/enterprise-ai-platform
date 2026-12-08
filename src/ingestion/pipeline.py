"""Module 1 pipeline part 2: join (inner / outer / left) -> aggregate -> save."""
from src.ingestion.pipeline_base import OUT, REPORTS, PipelineBase


class IngestionPipeline(PipelineBase):
    def _per_customer(self, value, func, prefix):
        t = self.orders.pivot_table(index="customer_id", columns="year", values=value, aggfunc=func, fill_value=0)
        return t.rename(columns=lambda y: f"{prefix}_{y}").rename_axis(columns=None).reset_index()

    def join(self):
        self.orders_known = self.orders.merge(self.customers[["customer_id", "region", "segment"]],
                                              on="customer_id", how="inner")
        check = (self.orders[["customer_id"]].drop_duplicates()
                 .merge(self.customers[["customer_id"]], on="customer_id", how="outer", indicator=True))
        n = check["_merge"].value_counts()
        self.log.append(f"INNER join orders x customers: {len(self.orders_known)} of {len(self.orders)} orders matched")
        self.log.append(f"OUTER join check: {n.get('left_only', 0)} order customer ids not in CRM, "
                        f"{n.get('right_only', 0)} customers with no orders, {n.get('both', 0)} in both")
        tickets = self.tickets.groupby("customer_id").agg(
            ticket_count=("ticket_id", "count"),
            negative_ticket_share=("sentiment", lambda s: round((s == "negative").mean(), 3))).reset_index()
        managers = self.employees[["emp_id", "name", "rating"]].rename(
            columns={"emp_id": "account_manager", "name": "manager_name", "rating": "manager_rating"})
        f = (self.customers
             .merge(self._per_customer("revenue_inr", "sum", "revenue"), on="customer_id", how="left")
             .merge(self._per_customer("order_id", "count", "orders"), on="customer_id", how="left")
             .merge(tickets, on="customer_id", how="left")
             .merge(managers, on="account_manager", how="left"))
        zero_cols = [c for c in f if c.startswith(("revenue_", "orders_"))] + ["ticket_count", "negative_ticket_share"]
        f[zero_cols] = f[zero_cols].fillna(0)
        self.features = f
        self.log.append(f"LEFT joins customers + revenue + orders + tickets + manager -> {len(f)} rows x {f.shape[1]} cols")
        return self

    def aggregate(self):
        ok = self.orders_known
        self.aggs = {
            "monthly_revenue": ok.groupby("order_month")["revenue_inr"].sum().round(0),
            "revenue_by_region": ok.groupby("region")["revenue_inr"].sum().round(0).sort_values(ascending=False),
            "revenue_by_product": ok.groupby("product")["revenue_inr"].agg(["sum", "mean", "count"]).round(0),
            "churn_by_contract": self.customers.groupby("contract_type")["churn"].mean().round(3),
            "charges_by_segment": self.customers.groupby("segment")["monthly_charges"]
                                      .agg(["mean", "median", "min", "max"]).round(0)}
        return self

    def save(self):
        OUT.mkdir(parents=True, exist_ok=True)
        REPORTS.mkdir(parents=True, exist_ok=True)
        self.customers.to_csv(OUT / "customers_clean.csv", index=False)
        self.orders.to_csv(OUT / "orders_clean.csv", index=False)
        self.employees.to_csv(OUT / "employees_clean.csv", index=False)
        self.tickets.to_json(OUT / "tickets_clean.json", orient="records", indent=1,
                             date_format="iso", force_ascii=False)
        self.features.to_csv(OUT / "customer_features.csv", index=False)
        for name, table in self.aggs.items():
            table.to_csv(OUT / f"agg_{name}.csv")
        (REPORTS / "ingestion_log.txt").write_text("\n".join(self.log), encoding="utf-8")
        return self

    def run(self):
        return self.load().clean().enrich().join().aggregate().save()


if __name__ == "__main__":
    p = IngestionPipeline().run()
    print("\n".join(p.log))
    print("\nRevenue by region (INR):\n", p.aggs["revenue_by_region"].to_string())
    print("\nChurn rate by contract:\n", p.aggs["churn_by_contract"].to_string())