"""Knowledge base part 2 - product guides, pricing and FAQs."""
from src.rag.docs_policies import doc

GUIDES = [
    doc("guide_novabooks.pdf", "NovaBooks User Guide", "guide", [
        ("1. Overview", "NovaBooks is GST-ready accounting software for invoicing, expenses and reports."),
        ("2. Tally integration", "Go to Settings > Integrations > Tally and install the Tally Connector. It supports Tally Prime 4.0 and later and syncs ledgers every 15 minutes."),
        ("3. Limits", "SMB plans can create up to 2,000 invoices per month. Mid-Market and Enterprise plans have no invoice limit."),
    ]),
    doc("guide_novahr.pdf", "NovaHR User Guide", "guide", [
        ("1. Overview", "NovaHR handles payroll, leave and attendance."),
        ("2. Payroll", "Payroll must be run by the 25th of each month so salaries are credited on the last working day. Payslips are emailed automatically."),
        ("3. Attendance devices", "NovaHR connects to biometric attendance devices from ZKTeco and eSSL. Device data syncs every 30 minutes."),
    ]),
    doc("guide_novacrm.pdf", "NovaCRM User Guide", "guide", [
        ("1. Overview", "NovaCRM manages leads, deals and the sales pipeline."),
        ("2. Importing contacts", "Contacts can be imported from CSV or directly from Google Sheets under Contacts > Import. SMB plans allow up to 50,000 contacts."),
        ("3. Email integration", "NovaCRM connects to Gmail and Outlook so emails are logged against each contact automatically."),
    ]),
    doc("guide_cloud_storage.pdf", "Cloud Storage User Guide", "guide", [
        ("1. Storage quota", "SMB accounts get 200 GB, Mid-Market 1 TB and Enterprise 5 TB. The maximum single file size is 5 GB."),
        ("2. Google Sheets sync", "Open Connectors > Google, sign in with a Google Workspace account and choose the folders to sync. Sheets sync automatically every 10 minutes."),
        ("3. Version history", "Previous versions of every file are kept for 30 days and can be restored from the file menu."),
    ]),
    doc("guide_training_pack.pdf", "Training Pack Guide", "guide", [
        ("1. What is included", "The Training Pack includes 6 live online sessions, all recordings and a completion certificate."),
        ("2. Licences", "Each licence is for one named user and is valid for 12 months from purchase. Licences can be moved to another user once."),
        ("3. Certificate", "Users who attend at least 5 of the 6 sessions and pass the final quiz receive the certificate."),
    ]),
]

PRICING = [
    doc("pricing_2026.pdf", "Price List 2026", "pricing", [
        ("1. Per-user monthly prices (INR)", "NovaBooks: SMB 499, Mid-Market 899. NovaHR: SMB 399, Mid-Market 749. NovaCRM: SMB 599, Mid-Market 999. Enterprise pricing is quoted per contract."),
        ("2. Storage and training", "Cloud Storage is included in every plan. Extra storage costs 1,500 INR per TB per month. The Training Pack costs 12,000 INR per licence."),
        ("3. Discounts", "Annual billing gets a 15% discount and two-year contracts get a 25% discount. Prices exclude 18% GST."),
    ]),
]

FAQS = [
    doc("faq_billing.pdf", "Billing FAQ", "faq", [
        ("Why was I charged twice?", "A duplicate charge is usually a payment retry. Raise a ticket with the transaction ID; the extra amount is refunded within 3 business days after confirmation."),
        ("Can I change my billing date?", "No. Invoices are always generated on the 1st of the month."),
        ("How do I download old invoices?", "Go to Billing > Invoices. Invoices from the last 7 years can be downloaded as PDF."),
    ]),
    doc("faq_account.pdf", "Account FAQ", "faq", [
        ("I am locked out of my account.", "After 5 wrong attempts the account locks for 30 minutes. Wait, or ask your admin to unlock you from the Users page."),
        ("How do I add a new user?", "Admins add users from Admin > Users > Invite. The new user gets an email invite valid for 7 days."),
        ("How do I change the account owner?", "The current owner can transfer ownership from Admin > Account > Transfer ownership. It needs OTP confirmation."),
    ]),
    doc("faq_technical.pdf", "Technical FAQ", "faq", [
        ("The screen goes white when I click Save.", "Clear the browser cache and use the latest Chrome or Edge. If it continues, send a screenshot and the browser version to support."),
        ("Which browsers are supported?", "The latest two versions of Chrome, Edge, Firefox and Safari."),
        ("Is there an API?", "Yes, a REST API with API keys from Settings > Developer. The rate limit is 600 requests per minute."),
    ]),
]