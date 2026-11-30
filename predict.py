"""Classify new tickets with the trained models.

    python predict.py "I was charged twice and need this fixed urgently"
    python predict.py --file new_tickets.csv --text-col ticket_text   # writes outputs/predictions.csv
"""
import argparse
import json
import joblib
import pandas as pd
from text_utils import clean_text, rule_priority


def load():
    return joblib.load("models/category_model.joblib"), joblib.load("models/priority_model.joblib")


def predict(texts, cat_model, pri_model):
    s = pd.Series(list(texts))
    clean = s.map(clean_text)
    cats = cat_model.predict(clean)
    cat_tag = " cat_" + pd.Series(cats).str.replace(r"\W+", "", regex=True)
    ml_pri = pri_model.predict(clean + cat_tag)
    # Escalate critical tickets with rules only if that strategy won during training
    escalate = json.load(open("outputs/metrics.json")).get("use_rule_escalation", False)
    out = [("High" if escalate and rule_priority(t, c) == "High" else p)
           for t, c, p in zip(s, cats, ml_pri)]
    return pd.DataFrame({"ticket_text": s, "category": cats, "priority": out})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?")
    ap.add_argument("--file"); ap.add_argument("--text-col", default="ticket_text")
    a = ap.parse_args()
    cm, pm = load()
    if a.file:
        res = predict(pd.read_csv(a.file)[a.text_col], cm, pm)
        res.to_csv("outputs/predictions.csv", index=False); print(res.head(10)); print("-> outputs/predictions.csv")
    elif a.text:
        r = predict([a.text], cm, pm).iloc[0]
        print(f"Category: {r.category}\nPriority: {r.priority}")
    else:
        ap.print_help()
