import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

THRESHOLD = 0.80  # below this, a human reviews the message

# first matching rule wins
TEAM_RULES = [
    ("Security & Fraud", ["stolen", "compromised", "not_recognised", "swallowed"]),
    ("Identity & Account", ["verify", "identity", "passcode", "personal_details",
                            "age_limit", "terminate", "country_support"]),
    ("Cards", ["card", "pin", "contactless", "atm", "cash_withdrawal"]),
    ("Payments & Transfers", ["transfer", "payment", "top_up", "balance", "pending",
                              "refund", "direct_debit", "transaction", "charge",
                              "exchange", "currency", "receiving", "declined"]),
]

def team_for(intent):
    for team, keywords in TEAM_RULES:
        if any(k in intent for k in keywords):
            return team
    return "General Support"

tokenizer = AutoTokenizer.from_pretrained("model")
model = AutoModelForSequenceClassification.from_pretrained("model").eval()

def triage(text, threshold=THRESHOLD):
    enc = tokenizer(text, truncation=True, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    conf, idx = probs.max(dim=0)
    intent = model.config.id2label[idx.item()]
    needs_human = conf.item() < threshold
    top = torch.topk(probs, 3)
    return {
        "intent": intent,
        "confidence": round(conf.item(), 3),
        "team": "Human Review" if needs_human else team_for(intent),
        "alternatives": [
            {"intent": model.config.id2label[i.item()], "confidence": round(p.item(), 3)}
            for p, i in zip(top.values, top.indices)
        ],
    }

if __name__ == "__main__":
    tests = [
        "My card has not arrived yet",
        "I was charged twice for my coffee",
        "Someone stole my phone and has my banking app",
        "What is the capital of France?",
        "hello",
    ]
    for t in tests:
        print(t, "->", triage(t))