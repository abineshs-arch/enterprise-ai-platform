"""Knowledge base part 1 - company policies (fictional company NovaSuite)."""
CO = "NovaSuite Technologies Pvt Ltd"


def doc(file, title, dtype, sections):
    return {"file": file, "title": title, "type": dtype, "sections": sections}


POLICIES = [
    doc("refund_policy.pdf", "Refund Policy", "policy", [
        ("1. Scope", f"This policy applies to all subscriptions sold by {CO}: NovaBooks, NovaHR, NovaCRM, Cloud Storage and the Training Pack."),
        ("2. Eligibility", "Monthly plans get a full refund if requested within 14 days of the payment date. Annual plans get a pro-rated refund if requested within 30 days of purchase. Two-year plans are not refundable after 30 days. Training Pack licences are non-refundable once the first live session has been attended."),
        ("3. Duplicate or wrong charges", "If a customer is charged twice or charged the wrong amount, the extra amount is refunded within 3 business days after the billing team confirms the error. The ticket must include the transaction ID and payment date."),
        ("4. Processing time", "Approved refunds are sent to the original payment method within 7 business days. Refund status can be checked in Billing > Refunds."),
    ]),
    doc("cancellation_policy.pdf", "Cancellation and Termination Policy", "policy", [
        ("1. How to cancel", "Only the account owner or an admin can cancel, from Admin > Subscription > Cancel or by emailing support."),
        ("2. Monthly plans", "Monthly plans can be cancelled at any time. Cancellation takes effect at the end of the current billing cycle."),
        ("3. Annual and two-year plans", "Annual and two-year plans need 30 days written notice. Ending a two-year contract early costs an early termination fee of 20% of the remaining contract value."),
        ("4. Data after cancellation", "After cancellation the account stays read-only for 60 days so data can be exported from Settings > Export. After 60 days all data is permanently deleted."),
    ]),
    doc("service_level_agreement.pdf", "Service Level Agreement (SLA)", "policy", [
        ("1. Uptime", "Monthly uptime target is 99.9% for Enterprise and 99.5% for SMB and Mid-Market. Planned maintenance on Sundays 1:00-3:00 AM IST is excluded and announced 72 hours ahead."),
        ("2. Response times", "First response targets: High priority within 1 hour (24x7 for Enterprise), Medium within 8 business hours, Low within 2 business days."),
        ("3. Service credits", "For each 0.5% below the uptime target the customer receives a credit of 10% of the monthly fee, up to a maximum of 50%. Credits must be claimed within 30 days of the incident."),
        ("4. Exclusions", "The SLA does not cover customer misconfiguration, outages of third-party tools such as Tally or Google Sheets, or force majeure events."),
    ]),
    doc("data_privacy_policy.pdf", "Data Privacy Policy", "policy", [
        ("1. Data location", "All customer data is stored in India: primary data centre in Mumbai, backup in Hyderabad."),
        ("2. Encryption and backups", "Data is encrypted with AES-256 at rest and TLS 1.3 in transit. Backups run daily and are kept for 35 days."),
        ("3. Customer rights", "Customers can ask for a copy or deletion of their data. Requests are completed within 30 days. Contact the Data Protection Officer at privacy@novasuite.example."),
        ("4. Breach notification", "Affected customers are notified within 72 hours of a confirmed data breach, as required by the DPDP Act 2023."),
    ]),
    doc("account_security_policy.pdf", "Account Security Policy", "policy", [
        ("1. Passwords", "Passwords need at least 12 characters with a number and a symbol. Admin passwords must be changed every 180 days."),
        ("2. Multi-factor authentication", "MFA is mandatory for admin accounts and recommended for all users. Supported methods are an authenticator app or SMS OTP."),
        ("3. Account lockout", "After 5 wrong password attempts the account is locked for 30 minutes. An admin can unlock it earlier from the Users page."),
        ("4. Password reset", "Password reset links are valid for 15 minutes and OTPs for 5 minutes. If the reset email does not arrive within 10 minutes, check the spam folder and then contact support."),
    ]),
    doc("billing_policy.pdf", "Billing and Payments Policy", "policy", [
        ("1. Invoices", "Invoices are generated on the 1st of every month and emailed to the billing contact. GST at 18% is added to every invoice."),
        ("2. Payment methods", "Accepted: UPI, credit or debit card and net banking. Enterprise customers may also pay by NEFT or RTGS with net 30 payment terms."),
        ("3. Failed payments", "A failed payment is retried automatically 3 times over 7 days. The account is suspended if the invoice is still unpaid 10 days after the due date. Overdue Enterprise invoices attract a late fee of 1.5% per month."),
        ("4. GST details", "The GSTIN can be updated in Billing > Tax details before the invoice date. Corrected invoices are issued within 5 business days."),
    ]),
    doc("support_policy.pdf", "Customer Support Policy", "policy", [
        ("1. Channels", "Email (support@novasuite.example) and in-app chat are available on all plans. Phone support is only for Enterprise customers."),
        ("2. Hours", "Support hours are Monday to Saturday, 9 AM to 7 PM IST. Enterprise High priority issues are handled 24x7."),
        ("3. Priority levels", "High: service down or payments blocked. Medium: a feature not working but a workaround exists. Low: questions and feature requests."),
        ("4. Escalation", "L1 agent, then L2 engineer if a High issue is unresolved after 4 hours, then the account manager, then the Head of Support. Customers can reply ESCALATE to any ticket to request escalation."),
    ]),
    doc("acceptable_use_policy.pdf", "Acceptable Use Policy", "policy", [
        ("1. Purpose", "This policy keeps the platform safe and fair for every customer."),
        ("2. Not allowed", "Illegal content, malware, spam, sharing logins between companies, and reselling the service without a partner agreement."),
        ("3. Limits", "The API rate limit is 600 requests per minute per account. Requests above the limit receive HTTP 429."),
        ("4. Enforcement", "Breaches lead to a warning, then suspension, then termination of the account."),
    ]),
]