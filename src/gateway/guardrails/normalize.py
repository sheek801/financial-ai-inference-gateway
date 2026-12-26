import re
import unicodedata

# Format characters, and marks such as the box in a keycap digit.
_INVISIBLE = {"Cf", "Me"}
_MINUS = "\u2212"
_APOSTROPHES = re.compile("[\u2018\u2019\u201b\u02bc\u02b9\u2032`\u00b4]")
_DOUBLE_QUOTES = re.compile("[\u201c\u201d\u201e\u2033]")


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
    """For matching patterns: lowercase, single spaces and straight quotes."""
    straight = _DOUBLE_QUOTES.sub('"', _APOSTROPHES.sub("'", normalize(text).lower()))
    return re.sub(r"\s+", " ", straight).strip()
