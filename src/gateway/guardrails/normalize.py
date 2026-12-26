import unicodedata


def normalize(text: str) -> str:
    """Undo common ways of disguising text: compatibility forms, invisible characters, non-ASCII digits."""
    out = []
    for char in unicodedata.normalize("NFKC", text):
        category = unicodedata.category(char)
        if category == "Cf":
            continue
        out.append(str(unicodedata.digit(char)) if category == "Nd" else char)
    return "".join(out)
