"""Shared text-cleaning + priority-rule logic (used by train.py and predict.py)."""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep negations - "not working" must not become "working"
STOP = set(ENGLISH_STOP_WORDS) - {"not", "no", "cannot", "never", "nor", "without"}
_url, _num, _punct = re.compile(r"https?://\S+"), re.compile(r"\d+"), re.compile(r"[^a-z\s]")


def clean_text(text: str) -> str:
    """Lowercase -> remove URLs/numbers/punctuation -> tokenize -> drop stop words
    -> light suffix stemming."""
    text = _url.sub(" ", str(text).lower())
    text = _num.sub(" ", text)
    text = _punct.sub(" ", text)
    tokens = [t for t in text.split() if t not in STOP and len(t) > 1]
    return " ".join(_stem(t) for t in tokens)


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


# ------------------------------------------------------------ priority rules
CRITICAL = ["system is down", "entire system", "none of the users", "without permission",
            "hacked", "data loss", "security", "outage", "charged twice", "deducted"]
URGENT_WORDS = ["urgent", "asap", "immediately", "critical", "right now", "emergency"]
CATEGORY_WEIGHT = {"Billing": 1, "Technical Issue": 2, "Account Access": 1.5,
                   "Shipping & Delivery": 1, "Feature Request": 0, "General Inquiry": 0}


def rule_priority_score(text: str, category: str) -> float:
    t = str(text).lower()
    score = CATEGORY_WEIGHT.get(category, 0.5)
    score += 3 * any(k in t for k in CRITICAL)
    score += 1.5 * any(k in t for k in URGENT_WORDS)
    score += 1 * any(k in t for k in ["crash", "error", "failed", "locked", "cannot", "not working"])
    return score


def rule_priority(text: str, category: str) -> str:
    s = rule_priority_score(text, category)
    return "High" if s >= 3 else "Medium" if s >= 1.2 else "Low"
