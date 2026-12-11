"""Knowledge base part 3 - release notes, incident reports, contracts, invoices.

Seeded random so the same documents are produced on every run.
"""
import random
from datetime import date, timedelta

from src.rag.docs_policies import CO, doc

rng = random.Random(2026)
CUSTOMERS = ["Sundaram Textiles", "Kaveri Foods", "Marina Logistics", "Bluepeak Retail",
             "Coromandel Pharma", "Velan Motors", "Tamarind Hotels", "Ganga Agro",
             "Skyline Builders", "Pearl Electronics", "Indus Fintech", "Lotus Clinics",
             "Orbit Learning", "Nilgiri Tea Co", "Harbor Shipping"]
CITIES = ["Chennai", "Coimbatore", "Bengaluru", "Hyderabad", "Mumbai", "Pune"]
PRICES = {"NovaBooks": 899, "NovaHR": 749, "NovaCRM": 999}
SIGNERS = ["Arun Prakash", "Meena Raghavan", "Vikram Iyer", "Lakshmi Narayanan"]


def inr(x):
    return f"Rs {x:,}"


RELEASES = [
    ("5.1", date(2026, 3, 10), "Tally Prime 4.0 support in NovaBooks and faster report exports.",
     "Duplicate payslip emails in NovaHR."),
    ("5.2", date(2026, 5, 22), "Two-way Google Sheets sync in Cloud Storage and WhatsApp alerts for invoices.",
     "White screen when saving large invoices."),
    ("5.3", date(2026, 8, 14), "Pipeline forecasting in NovaCRM and bulk user import for admins.",
     "Password reset emails delayed by up to 20 minutes."),
    ("5.4", date(2026, 11, 5), "Mandatory MFA for admin accounts and the new GST e-invoice format.",
     "Cloud Storage version history not showing files older than 7 days."),
]
RELEASE_DOCS = [doc(f"release_notes_v{v}.pdf", f"Release Notes - Version {v}", "release_notes", [
    ("Release date", f"Version {v} was released on {d:%d %B %Y}."),
    ("New features", new),
    ("Bug fixes", f"Fixed: {fix}"),
]) for v, d, new, fix in RELEASES]

INCIDENTS = [
    ("INC-2026-014", date(2026, 2, 3), "Cloud Storage", 95, "uploads failed for users in South India.",
     "An expired TLS certificate on the upload gateway.", "Certificate renewed and renewal alerts added."),
    ("INC-2026-031", date(2026, 4, 18), "NovaBooks", 42, "invoices could not be generated.",
     "A database migration locked the invoices table.", "Migration rolled back and rerun in the maintenance window."),
    ("INC-2026-047", date(2026, 6, 9), "Payments", 180, "some UPI payments were charged twice.",
     "A payment-gateway timeout triggered automatic retries.",
     "Retry logic fixed and all duplicate charges refunded within 3 business days."),
    ("INC-2026-058", date(2026, 8, 27), "Login", 35, "users could not log in with SMS OTP.",
     "The SMS provider had an outage.", "Traffic moved to a backup SMS provider."),
    ("INC-2026-072", date(2026, 10, 30), "NovaHR", 120, "payroll runs were stuck in processing.",
     "A queue worker ran out of memory.", "Worker memory increased and monitoring added."),
]
INCIDENT_DOCS = [doc(f"incident_{i.lower()}.pdf", f"Incident Report {i}", "incident", [
    ("Summary", f"On {d:%d %B %Y} the {svc} service was affected for {mins} minutes: {impact}"),
    ("Root cause", cause),
    ("Resolution", fix),
    ("Service credits", "Affected Enterprise customers received service credits as per the SLA."
     if mins > 60 else "No service credits were due because the outage lasted under 60 minutes."),
]) for i, d, svc, mins, impact, cause, fix in INCIDENTS]


def make_contract(n, cust):
    start = date(2026, rng.randint(1, 10), rng.randint(1, 28))
    term = rng.choice([12, 24, 36])
    products = rng.sample(list(PRICES), rng.randint(1, 3))
    users = rng.choice([25, 50, 80, 120, 200])
    monthly = sum(PRICES[p] for p in products) * users
    notice = rng.choice([30, 60, 90])
    tier = "Enterprise" if users >= 80 else "Mid-Market"
    end = start + timedelta(days=round(term * 30.44))
    cid = f"CTR-2026-{101 + n}"
    d = doc(f"contract_{cust.lower().replace(' ', '_')}.pdf",
            f"Master Subscription Agreement - {cust}", "contract", [
        ("1. Parties", f"Agreement {cid} is between {CO} (the Provider) and {cust} Pvt Ltd, "
                       f"{rng.choice(CITIES)} (the Customer)."),
        ("2. Term", f"The agreement starts on {start:%d %B %Y} and runs for {term} months, ending on "
                    f"{end:%d %B %Y}. It renews automatically for 12 months unless either party gives "
                    f"{notice} days written notice."),
        ("3. Services and fees", f"Products: {', '.join(products)} for {users} users. Monthly fee: "
                                 f"{inr(monthly)} plus 18% GST. Total contract value: "
                                 f"{inr(monthly * term)} plus GST."),
        ("4. Service levels", f"Support tier: {tier}. Uptime and service credits follow the NovaSuite SLA."),
        ("5. Payment terms", "Invoices are payable within 30 days. Overdue amounts attract interest of 1.5% per month."),
        ("6. Termination", "Either party may terminate for material breach after 30 days notice to fix it. "
                           "Early termination by the Customer costs 20% of the remaining contract value."),
        ("7. Liability", "Each party's total liability is capped at the fees paid in the previous 12 months."),
        ("8. Signatures", f"Signed for {CO} by {rng.choice(SIGNERS)}, Head of Sales, and for {cust} "
                          f"Pvt Ltd by its authorised signatory."),
    ])
    return d, {"cust": cust, "products": products, "users": users, "monthly": monthly}


def make_invoice(n, c):
    no = f"INV-2026-{1001 + n}"
    lines = [f"{p}: {c['users']} users x {inr(PRICES[p])} = {inr(PRICES[p] * c['users'])}"
             for p in c["products"]]
    sub = c["monthly"]
    gst = round(sub * 0.18)
    status = rng.choice(["Paid", "Paid", "Unpaid", "Overdue"])
    return doc(f"invoice_{no.lower().replace('-', '_')}.pdf", f"Tax Invoice {no}", "invoice", [
        ("Invoice details", f"Invoice number {no}, dated 01 November 2026, issued by {CO} to "
                            f"{c['cust']} Pvt Ltd for the billing period November 2026."),
        ("Line items", " | ".join(lines)),
        ("Totals", f"Subtotal {inr(sub)}. GST 18%: {inr(gst)}. Total payable: {inr(sub + gst)}."),
        ("Payment", f"Due date: 01 December 2026 (net 30). Status: {status}."),
    ])


CONTRACTS, INVOICES = [], []
for _n, _cust in enumerate(CUSTOMERS):
    _d, _info = make_contract(_n, _cust)
    CONTRACTS.append(_d)
    INVOICES.append(make_invoice(_n, _info))

RECORDS = RELEASE_DOCS + INCIDENT_DOCS + CONTRACTS + INVOICES