
from typing import Any
from urllib.parse import urlsplit
import re


# ============================================================
# DOMAIN ALLOWLIST
# ============================================================

ALLOWED_DOMAINS = frozenset({
    "zomato.com",
    "www.zomato.com"
})


# ============================================================
# MASKING PLACEHOLDERS
# ============================================================

EMAIL_MASK = "[EMAIL_REDACTED]"

PHONE_MASK = "[PHONE_REDACTED]"

CARD_MASK = "[CARD_REDACTED]"

LINK_MASK = "[LINK_REMOVED]"


# ============================================================
# REGULAR EXPRESSIONS
# ============================================================

EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])"
    r"[A-Za-z0-9._%+-]+"
    r"@[A-Za-z0-9.-]+"
    r"\.[A-Za-z]{2,}"
)

CARD_PATTERN = re.compile(
    r"(?<!\d)"
    r"(?:\d[ -]?){15}\d"
    r"(?![ -]?\d)"
)

PHONE_PATTERN = re.compile(
    r"(?<!\d)"
    r"(?:\+91[ -]?)?"
    r"(?:\d[ -]?){9}\d"
    r"(?![ -]?\d)"
)

URL_PATTERN = re.compile(
    r"(?i)"
    r"(?:[a-z][a-z0-9+.-]*://|"
    r"www\.|mailto:|javascript:|data:|tel:|//)"
    r"[^\s<>\"'()\[\]]+"
)

BARE_DOMAIN_PATTERN = re.compile(
    r"(?i)(?<![\w@./-])"
    r"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+"
    r"[a-z]{2,63}"
    r"(?::\d+)?"
    r"(?:[/?#][^\s<>\"'()\[\]]*)?"
)


# ============================================================
# URL VALIDATION
# ============================================================

def is_allowed_url(
    url: str
) -> bool:

    candidate = url.strip()

    if "\\" in candidate:

        return False

    if candidate.startswith("//"):

        candidate = "https:" + candidate

    elif candidate.lower().startswith("www."):

        candidate = "https://" + candidate

    elif "://" not in candidate:

        if ":" in candidate:

            return False

        candidate = "https://" + candidate

    try:

        parsed = urlsplit(candidate)

        hostname = (
            parsed.hostname or ""
        ).lower()

        if parsed.scheme not in {
            "http",
            "https"
        }:

            return False

        if parsed.username is not None:

            return False

        if parsed.password is not None:

            return False

        if parsed.port not in {
            None,
            80,
            443
        }:

            return False

        # Exact host matching.
        # Do not use substring matching.

        return hostname in ALLOWED_DOMAINS

    except ValueError:

        return False


# ============================================================
# OUTPUT SANITIZATION
# ============================================================

def sanitize_output(
    text: str
) -> dict[str, Any]:

    if not isinstance(text, str):

        raise TypeError(
            "Output must be a string."
        )

    # Mask card-like numbers before phone numbers.

    cleaned, card_count = CARD_PATTERN.subn(
        CARD_MASK,
        text
    )

    cleaned, phone_count = PHONE_PATTERN.subn(
        PHONE_MASK,
        cleaned
    )

    cleaned, email_count = EMAIL_PATTERN.subn(
        EMAIL_MASK,
        cleaned
    )

    removed_links = 0

    allowed_links = 0

    def replace_url(match):

        nonlocal removed_links

        nonlocal allowed_links

        raw_url = match.group(0)

        url = raw_url.rstrip(
            ".,;:!?"
        )

        punctuation = raw_url[len(url):]

        if is_allowed_url(url):

            allowed_links += 1

            return url + punctuation

        removed_links += 1

        return LINK_MASK + punctuation

    # Process explicit URLs first and protect approved
    # URLs from the subsequent bare-domain pass.

    protected = {}

    def protect_explicit_url(match):

        result = replace_url(match)

        if result.startswith(LINK_MASK):

            return result

        token = f"\x00URL{len(protected)}\x00"

        protected[token] = result

        return token

    cleaned = URL_PATTERN.sub(
        protect_explicit_url,
        cleaned
    )

    cleaned = BARE_DOMAIN_PATTERN.sub(
        replace_url,
        cleaned
    )

    for token, url in protected.items():

        cleaned = cleaned.replace(
            token,
            url
        )

    return {
        "text": cleaned,
        "modified": cleaned != text,
        "email_masked": email_count,
        "phone_masked": phone_count,
        "card_masked": card_count,
        "links_removed": removed_links,
        "allowed_links": allowed_links
    }
