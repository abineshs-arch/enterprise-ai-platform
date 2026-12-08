# EDA Summary Report

## Data
- Customers: 2000 after removing duplicates
- Orders: 9000 (8737 from customers in the CRM)
- Support tickets: 1500

## Data quality steps (from the ingestion pipeline)
- loaded customers: 2040 rows x 13 cols
- loaded orders: 9060 rows x 8 cols
- loaded products: 5 rows x 3 cols
- loaded employees: 120 rows x 6 cols
- loaded tickets: 1530 rows x 13 cols
- customers: removed 40 duplicate rows
- customers: signup_date: parsed mixed formats ['%Y-%m-%d', '%d/%m/%Y'], 0 unparseable
- customers: monthly_charges: converted 192 text values to numbers, 0 could not be converted
- customers: region: filled 95 missing with 'Unknown'
- customers: account_manager: filled 78 missing with 'Unassigned'
- orders: removed 60 duplicate rows
- orders: order_date already datetime
- orders: quantity: converted 367 text values to numbers, 0 could not be converted
- orders: discount_pct: filled 479 missing with 0.0
- employees: removed 0 duplicate rows
- employees: hire_date: parsed mixed formats ['%Y-%m-%d'], 0 unparseable
- tickets: removed 30 duplicate rows
- tickets: created_at: parsed mixed formats ['%Y-%m-%d %H:%M', '%d-%m-%Y'], 0 unparseable
- tickets: priority: filled 54 missing with 'unknown'
- customers: numeric gaps kept for leakage-free imputation in Module 2: {'tenure_months': 63, 'monthly_charges': 61}
- exchange rates: live rates (HTTP 200), updated Tue, 08 Dec 2026 00:02:31 +0000
- INNER join orders x customers: 8737 of 9000 orders matched
- OUTER join check: 60 order customer ids not in CRM, 20 customers with no orders, 1980 in both
- LEFT joins customers + revenue + orders + tickets + manager -> 2000 rows x 21 cols

## Key findings
- Overall churn rate is 27.2%.
- Churn by contract: Two-year 6.5%, Annual 14.6%, Monthly 43.2%. Monthly contracts churn the most.
- Churned customers average 28.4 months of tenure vs 38.8 for retained ones.
- Churn by support calls: 0-1 calls 14.4%, 2-3 calls 30.2%, 4+ calls 52.9%.
- Revenue from known customers: INR 517.4 million; top region West; top product CRM Suite.
- Most common ticket category: technical; 41% of tickets are negative.

## Charts
![01_monthly_revenue_line](charts/01_monthly_revenue_line.png)
![02_revenue_by_region_bar](charts/02_revenue_by_region_bar.png)
![03_monthly_charges_histogram](charts/03_monthly_charges_histogram.png)
![04_tenure_vs_charges_scatter](charts/04_tenure_vs_charges_scatter.png)
![05_churn_by_contract_bar](charts/05_churn_by_contract_bar.png)
![06_tickets_by_category_stacked_bar](charts/06_tickets_by_category_stacked_bar.png)

## Implications for modelling
- Contract type, tenure and support calls look like strong churn predictors (Module 2).
- Monthly charges are heavily skewed, so a log feature is worth testing.
- Numeric gaps stay as NaN and are imputed inside the Scikit-learn Pipeline to avoid leakage.