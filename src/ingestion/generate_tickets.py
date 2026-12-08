"""Generate 1,500 support tickets (JSON) with labels: category, intent, priority, sentiment and
entities (names, dates, amounts). Each intent has 6 phrasings; phrase_id lets Module 3 test on
phrasings the models never saw in training. Some mess on purpose: missing priority, duplicates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
rng = np.random.default_rng(7)

INTENTS = {
    ("billing", "invoice_request"): [
        "Please send me the invoice for the {amt} payment made on {date}.",
        "I need a GST invoice for my {product} purchase of {amt}.",
        "Can you share a copy of the bill dated {date}? Amount was {amt}.",
        "Our accounts team is asking for the tax receipt for {amt}.",
        "Where can I download the statement for the {date} charge of {amt}?",
        "Kindly mail the paperwork for what we paid on {date} ({amt})."],
    ("billing", "payment_failed"): [
        "My payment of {amt} failed on {date} but money was debited.",
        "The card was declined when paying {amt} for {product}.",
        "Transaction of {amt} shows pending since {date}.",
        "UPI payment went through on my side but your system shows unpaid.",
        "We tried to pay {amt} twice on {date} and both attempts bounced.",
        "Money left our bank account on {date} yet the order still says awaiting funds."],
    ("technical", "report_bug"): [
        "{product} crashes every time I open the dashboard since {date}.",
        "Getting error 500 when exporting reports in {product}.",
        "The sync in {product} stopped working after the update on {date}.",
        "Charts are blank and the page keeps loading forever.",
        "Since {date} the mobile app freezes on the login screen.",
        "Screens go white and nothing responds when I click save in {product}."],
    ("technical", "integration_help"): [
        "How do I connect {product} to our Tally software?",
        "Need help setting up the API key for {product} integration.",
        "Can {product} sync with Google Sheets automatically?",
        "Webhook from {product} is not reaching our server, please guide.",
        "What are the steps to link our ERP with {product}?",
        "Looking for documentation to plug {product} into our in-house tools."],
    ("account", "password_reset"): [
        "I forgot my password and the reset link is not coming.",
        "Please reset the login for user {name}.",
        "Locked out of my account after three wrong attempts on {date}.",
        "The OTP for password change never arrives on my phone.",
        "Can't sign in, it says my credentials are invalid.",
        "Unable to get back into the portal, the recovery email never shows up."],
    ("account", "cancel_subscription"): [
        "I want to cancel my {product} subscription from {date}.",
        "Please stop auto-renewal for our plan worth {amt}.",
        "We are moving to another vendor, close our account.",
        "Terminate the {product} contract at the end of this month.",
        "Do not renew us next cycle, we no longer need {product}.",
        "Kindly end our membership, the service is not useful for us anymore."],
    ("refund", "request_refund"): [
        "I was charged {amt} twice, please refund one payment.",
        "Requesting refund of {amt} for {product} bought on {date}.",
        "We cancelled within 14 days, return our {amt}.",
        "Please reverse the wrong charge of {amt} from {date}.",
        "Give us our money back for the unused {product} licence.",
        "We expect the {amt} to be credited back to our account soon."],
    ("refund", "refund_status"): [
        "When will my refund of {amt} be processed?",
        "Refund approved on {date} but not received yet.",
        "Any update on the {amt} reversal for {product}?",
        "It has been two weeks since the refund was promised.",
        "Track the status of my refund request from {date}.",
        "Still waiting to see the returned amount of {amt} in my bank."],
}
NEG = ["This is very frustrating.", "Third time I am writing, terrible service!", "Extremely disappointed."]
POS = ["Thanks for the quick help earlier.", "Appreciate your support team.", "You have been great so far."]
CRITICAL = {"payment_failed", "report_bug", "password_reset"}
FIRST = ["Arun", "Priya", "Karthik", "Divya", "Rahul", "Sneha", "Vijay", "Meena", "Ravi", "Kavya"]
LAST = ["Kumar", "Raman", "Sharma", "Iyer", "Reddy", "Nair", "Mehta", "Patel"]
PRODUCTS = ["CRM Suite", "Analytics Pro", "Support Desk", "Cloud Storage", "Training Pack"]


def make_ticket(i, cust_ids):
    (category, intent), templates = list(INTENTS.items())[rng.integers(len(INTENTS))]
    pid = int(rng.integers(len(templates)))
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(rng.integers(0, 330)))
    date = day.strftime("%d %B %Y")
    value = int(rng.integers(5, 500)) * 100
    amt = f"₹{value:,}" if rng.random() < .5 else f"Rs {value:,}"
    tpl = templates[pid]
    body = tpl.format(amt=amt, date=date, name=name, product=rng.choice(PRODUCTS))
    names = [name] if "{name}" in tpl else []
    if rng.random() < .6:
        body = f"Hi, this is {name}. " + body
        names = [name]
    sentiment = str(rng.choice(["negative", "neutral", "positive"], p=[.4, .4, .2]))
    if sentiment == "negative":
        body += " " + str(rng.choice(NEG))
    elif sentiment == "positive":
        body += " " + str(rng.choice(POS))
    urgent = rng.random() < .2
    if urgent:
        body = "URGENT: " + body
        priority = "high"
    elif intent in CRITICAL and sentiment == "negative":
        priority = "high"
    elif intent in {"integration_help", "refund_status", "invoice_request"}:
        priority = "low" if rng.random() < .6 else "medium"
    else:
        priority = "medium"
    created = day + pd.Timedelta(hours=int(rng.integers(0, 24)))
    return {"ticket_id": f"T{i:05d}", "customer_id": str(rng.choice(cust_ids)),
            "created_at": created.strftime("%Y-%m-%d %H:%M") if rng.random() < .8 else created.strftime("%d-%m-%Y"),
            "channel": str(rng.choice(["email", "chat", "phone"])), "text": body,
            "category": category, "intent": intent,
            "priority": priority if rng.random() > .03 else None,     # some missing labels
            "sentiment": sentiment, "phrase_id": pid,
            "entities": {"names": names, "dates": [date] if "{date}" in tpl else [],
                         "amounts": [amt] if "{amt}" in tpl else []}}


def main(n=1500):
    cust_ids = pd.read_csv(RAW / "customers.csv")["customer_id"].drop_duplicates().tolist()
    tickets = [make_ticket(i, cust_ids) for i in range(1, n + 1)]
    tickets += [dict(t) for t in rng.choice(tickets, 30, replace=False)]     # 30 duplicate tickets
    (RAW / "support_tickets.json").write_text(json.dumps(tickets, indent=1, ensure_ascii=False), encoding="utf-8")
    df = pd.DataFrame(tickets)
    print(f"support_tickets.json: {len(df)} tickets")
    print(df["category"].value_counts().to_string())
    print("priority:", df["priority"].value_counts(dropna=False).to_dict())
    print("example:", df.loc[0, "text"])


if __name__ == "__main__":
    main()