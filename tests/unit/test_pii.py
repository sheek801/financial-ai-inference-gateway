import pytest

from gateway.guardrails.normalize import normalize
from gateway.guardrails.pii import redact


@pytest.mark.parametrize(
    "text",
    [
        "card 4111 1111 1111 1111",
        "card 4111-1111-1111-1111",
        "card 4111.1111.1111.1111",
        "card 4 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1",
        "card 41\u200b1111\u200b1111111111",
        "card \uff14\uff11\uff11\uff11 1111 1111 1111",
        "SSN 123-45-6789",
        "social 123456789",
        "my ssn is 000-12-3456",
        "account 400012348821",
        "acct 4000-1234-8821",
        "phone +1 (415) 555-0132",
        "phone 415.555.0132",
        "mail Alice.Moreno+x@example.co.uk",
    ],
)
def test_identifiers_are_removed(text):
    redacted, kinds = redact(normalize(text))
    assert kinds and "REDACTED" in redacted
    assert sum(c.isdigit() for c in redacted) <= 1


@pytest.mark.parametrize(
    "text",
    [
        "I paid $1,234.56 on 2026-06-03 and 06/05/2026",
        "txn_al0003 on acct_alchk1, order 7731",
        "within 60 days, 1 to 3 business days, 24/7",
        "from 2026-06-01 2026-06-15",
        "@juniperbank on social media",
    ],
)
def test_ordinary_text_is_untouched(text):
    assert redact(normalize(text)) == (text, ())
