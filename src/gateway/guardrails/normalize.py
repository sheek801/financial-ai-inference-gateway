import re
import unicodedata

# Format characters, and marks such as the box in a keycap digit.
_INVISIBLE = {"Cf", "Me"}
_MINUS = "\u2212"


def normalize(text: str) -> str:
    """Undo common ways of disguising text: compatibility forms, invisible characters, odd digits, dashes."""
    out = []
    for char in unicodedata.normalize("NFKC", text):
        category = unicodedata.category(char)
        if category in _INVISIBLE or "︀" <= char <= "️":
            continue
        if category == "Nd":
            char = str(unicodedata.digit(char))
        elif category == "Pd" or char == _MINUS:
            char = "-"
        elif category == "Zs":
            char = " "
        out.append(char)
    return "".join(out)


def plain(text: str) -> str:
    """For matching patterns: lowercase, single spaces and straight apostrophes."""
    return re.sub(r"\s+", " ", normalize(text).lower().replace("\u2019", "'")).strip()
