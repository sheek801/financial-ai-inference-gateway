import unicodedata

# Format characters, and marks such as the box in a keycap digit.
_INVISIBLE = {"Cf", "Me"}


def normalize(text: str) -> str:
    """Undo common ways of disguising text: compatibility forms, invisible characters, non-ASCII digits."""
    out = []
    for char in unicodedata.normalize("NFKC", text):
        category = unicodedata.category(char)
        if category in _INVISIBLE or "\ufe00" <= char <= "\ufe0f":
            continue
        out.append(str(unicodedata.digit(char)) if category == "Nd" else char)
    return "".join(out)
