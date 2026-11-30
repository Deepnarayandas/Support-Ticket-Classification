"""Generate a synthetic customer-support ticket dataset (text, category, priority).

If you have a real dataset (e.g. Kaggle "Customer Support Ticket Dataset"),
skip this and pass it to train.py with --data / --text-col / --category-col / --priority-col.
"""
import random
import pandas as pd

random.seed(7)

TEMPLATES = {
    "Billing": [
        "I was charged twice for my {plan} subscription this month",
        "Please refund the {amount} charge on my invoice, I cancelled last week",
        "My invoice shows the wrong amount and the tax looks incorrect",
        "Payment failed but money was deducted from my card",
        "How do I update my credit card details for billing",
        "I was billed after my free trial ended without any notice",
        "Need a copy of my receipt for the last payment",
    ],
    "Technical Issue": [
        "The app keeps crashing every time I open the {feature} page",
        "I get a 500 error when uploading a file, nothing works",
        "The website is extremely slow and the dashboard will not load",
        "Our entire system is down and none of the users can work",
        "Sync between my phone and laptop stopped working",
        "The {feature} export button does nothing when I click it",
        "Getting a timeout error whenever I try to generate a report",
    ],
    "Account Access": [
        "I cannot log in, it says my password is incorrect",
        "I never received the password reset email",
        "My account got locked after too many login attempts",
        "How do I enable two factor authentication on my account",
        "I want to change the email address linked to my account",
        "Someone accessed my account without permission, please help immediately",
        "Unable to verify my account, the verification code never arrives",
    ],
    "Feature Request": [
        "It would be great if you added a dark mode option",
        "Can you add the ability to export data to Excel",
        "Please consider adding integration with Slack",
        "We would love a bulk edit option for the {feature} section",
        "Suggestion: add a mobile widget for quick access",
        "Is there a plan to support multiple languages in the future",
    ],
    "Shipping & Delivery": [
        "My order {order} has not arrived and it is two weeks late",
        "The package was delivered to the wrong address",
        "Tracking number shows no movement for five days",
        "I received a damaged item and need a replacement",
        "Can I change the delivery address for my order {order}",
        "Item missing from my shipment, only one of two arrived",
    ],
    "General Inquiry": [
        "What are your customer support working hours",
        "Do you offer discounts for students or non profits",
        "Where can I find documentation for the {feature}",
        "Can you tell me more about the difference between your {plan} plans",
        "How do I contact the sales team about a partnership",
        "Do you have a privacy policy I can read",
    ],
}
FILL = {"plan": ["Pro", "Premium", "Basic", "Enterprise"],
        "amount": ["$49", "$120", "$19.99", "$299"],
        "feature": ["analytics", "billing", "reports", "profile", "settings", "search"],
        "order": ["#48213", "#90112", "#33871", "#70455"]}

URGENT = ["urgent", "asap", "immediately", "critical", "right now", "as soon as possible"]
CALM = ["when you get a chance", "no rush", "whenever possible", "just wondering", ""]
FILLERS = ["Hi team,", "Hello,", "Good morning,", "Dear support,", "Hey,", ""]
CLOSERS = ["Thanks.", "Thank you!", "Regards.", "Please help.", "Appreciate your help.", ""]

CATEGORY_BASE = {"Billing": 1, "Technical Issue": 2, "Account Access": 1.5,
                 "Feature Request": 0, "Shipping & Delivery": 1, "General Inquiry": 0}
HIGH_WORDS = ["down", "crash", "charged twice", "without permission", "deducted",
              "none of the users", "locked", "urgent", "immediately", "critical", "asap"]

def priority_for(text, cat):
    score = CATEGORY_BASE[cat] + sum(w in text.lower() for w in HIGH_WORDS) * 1.5
    score += random.choice([-0.6, 0, 0, 0.6])             # human labelling noise
    return "High" if score >= 3 else "Medium" if score >= 1.2 else "Low"

rows = []
for _ in range(3000):
    cat = random.choice(list(TEMPLATES))
    body = random.choice(TEMPLATES[cat]).format(**{k: random.choice(v) for k, v in FILL.items()})
    tail = random.choice(URGENT) if random.random() < 0.18 else random.choice(CALM)
    text = " ".join(p for p in [random.choice(FILLERS), body + ".", tail, random.choice(CLOSERS)] if p)
    if random.random() < 0.04:                              # label noise
        cat_label = random.choice(list(TEMPLATES))
    else:
        cat_label = cat
    rows.append({"ticket_text": text, "category": cat_label, "priority": priority_for(text, cat)})

pd.DataFrame(rows).to_csv("data/support_tickets.csv", index=False)
print("Saved data/support_tickets.csv", len(rows), "rows")
