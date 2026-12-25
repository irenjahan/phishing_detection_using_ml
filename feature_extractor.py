import math
import re
from urllib.parse import parse_qs, urlparse

# Global constants in ALL_CAPS
SUSPICIOUS_WORDS = {
    "login", "verify", "update", "secure", "signin",
    "account", "bank", "payment", "wallet", "paypal",
    "confirm", "support", "billing", "password",
    "free", "bonus", "gift", "reward", "unlock",
    "recover", "authentication"
}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co",
    "ow.ly", "is.gd", "buff.ly", "cutt.ly",
    "rebrand.ly", "shorturl.at"
}

SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "work",
    "click", "country", "kim", "men", "xyz", "top"
}

BRANDS = [
    "paypal", "apple", "amazon", "microsoft", "google",
    "facebook", "netflix", "bkash", "aarong", "nagad",
    "github", "linkedin", "dropbox", "onedrive", "steam",
    "office365", "icloud", "instagram"
]


def shannon_entropy(text):
    if not text:
        return 0.0
    entropy = 0.0
    for c in set(text):
        p = text.count(c) / len(text)
        entropy -= p * math.log2(p)
    return entropy


def longest_run(pattern, text):
    matches = re.findall(pattern, text)
    if not matches:
        return 0
    return max(len(m) for m in matches)


def extract_features(url):
    features = {}

    # --- FIX 1: Enforce scheme so urlparse extracts hostname correctly ---
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""
    lowered = url.lower()
    lowered_host = hostname.lower()

    # -----------------------
    # Basic lengths
    # -----------------------
    features["url_length"] = len(url)
    features["hostname_length"] = len(hostname)
    features["path_length"] = len(path)
    features["query_length"] = len(query)
    features["fragment_length"] = len(fragment)

    # -----------------------
    # Character counts
    # -----------------------
    chars = {
        ".": "nb_dots",
        "-": "nb_hyphens",
        "_": "nb_underscores",
        "/": "nb_slashes",
        "?": "nb_questionmarks",
        "=": "nb_equals",
        "&": "nb_ampersands",
        "@": "nb_at",
        "%": "nb_percent",
        ":": "nb_colons",
        ";": "nb_semicolons",
        ",": "nb_commas",
        "$": "nb_dollar",
        "~": "nb_tilde",
        "*": "nb_star",
        "+": "nb_plus",
        " ": "nb_space",
    }

    for symbol, name in chars.items():
        features[name] = url.count(symbol)

    features["nb_double_slash"] = url.count("//")

    # -----------------------
    # Character statistics
    # -----------------------
    digits = sum(c.isdigit() for c in url)
    letters = sum(c.isalpha() for c in url)
    uppercase = sum(c.isupper() for c in url)

    features["digit_count"] = digits
    features["letter_count"] = letters
    features["digit_ratio_url"] = digits / max(len(url), 1)
    features["letter_ratio_url"] = letters / max(len(url), 1)
    features["uppercase_ratio"] = uppercase / max(len(url), 1)

    # -----------------------
    # Hostname features
    # -----------------------
    host_tokens = [x for x in hostname.split(".") if x]

    features["num_subdomains"] = max(len(host_tokens) - 2, 0)
    features["subdomain_depth"] = max(len(host_tokens) - 2, 0)
    features["hostname_digit_count"] = sum(c.isdigit() for c in hostname)
    features["hostname_digit_ratio"] = (
        features["hostname_digit_count"] / max(len(hostname), 1)
    )

    features["hostname_dot_count"] = hostname.count(".")
    features["hostname_hyphen_count"] = hostname.count("-")
    features["hostname_token_count"] = len(host_tokens)

    token_lengths = [len(t) for t in host_tokens]

    features["max_hostname_token_length"] = max(token_lengths, default=0)
    features["min_hostname_token_length"] = min(token_lengths, default=0)
    features["avg_hostname_token_length"] = (
        sum(token_lengths) / len(token_lengths) if token_lengths else 0
    )

    features["has_ip_address"] = int(
        re.fullmatch(r"\d+\.\d+\.\d+\.\d+", hostname) is not None
    )

    features["has_port"] = int(parsed.port is not None)
    features["punycode"] = int("xn--" in lowered_host)
    features["has_www"] = int(lowered_host.startswith("www."))

    # -----------------------
    # Path features
    # -----------------------
    path_tokens = [x for x in re.split(r"[\/_\-\.]", path) if x]

    features["path_depth"] = len([x for x in path.split("/") if x])
    features["path_token_count"] = len(path_tokens)

    path_lengths = [len(x) for x in path_tokens]

    features["max_path_token_length"] = max(path_lengths, default=0)
    features["min_path_token_length"] = min(path_lengths, default=0)
    features["avg_path_token_length"] = (
        sum(path_lengths) / len(path_lengths) if path_lengths else 0
    )

    features["parameter_count"] = len(parse_qs(query))

    features["has_file_extension"] = int(
        re.search(r"\.[a-zA-Z0-9]{1,5}$", path) is not None
    )

    # -----------------------
    # Entropy / randomness
    # -----------------------
    features["url_entropy"] = shannon_entropy(url)
    features["hostname_entropy"] = shannon_entropy(hostname)
    features["path_entropy"] = shannon_entropy(path)

    features["max_repeated_character_run"] = longest_run(r"(.)\1+", url)
    features["longest_digit_run"] = longest_run(r"\d+", url)
    features["longest_alpha_run"] = longest_run(r"[A-Za-z]+", url)

    # -----------------------
    # Protocol / TLD
    # -----------------------
    features["uses_https"] = int(parsed.scheme.lower() == "https")

    tld = host_tokens[-1].lower() if host_tokens else ""
    features["tld_length"] = len(tld)
    features["is_suspicious_tld"] = int(tld in SUSPICIOUS_TLDS)

    features["double_slash_after_scheme"] = int(
        "://" in url and "//" in url.split("://", 1)[1]
    )

    features["http_token_in_path"] = int("http" in path.lower())

    # -----------------------
    # Generic token statistics
    # -----------------------
    tokens = [x for x in re.split(r"[\/\.\-_\?=&]+", lowered) if x]
    lengths = [len(x) for x in tokens]

    features["token_count"] = len(tokens)
    features["shortest_token_length"] = min(lengths, default=0)
    features["longest_token_length"] = max(lengths, default=0)
    features["average_token_length"] = (
        sum(lengths) / len(lengths) if lengths else 0
    )

    # -----------------------
    # Phishing heuristics (Tokenized & Disambiguated)
    # -----------------------
    url_words = set(re.findall(r"[a-z0-9]+", lowered))
    path_words = set(re.findall(r"[a-z0-9]+", path.lower()))

    # Count suspicious keywords
    features["phishing_keyword_count"] = sum(
        1 for word in SUSPICIOUS_WORDS if word in url_words
    )

    # Brand heuristics:
    # 1. Brand in path/subdomain (suspicious)
    # 2. Brand in main domain (legitimate)
    primary_domain = ".".join(host_tokens[-2:]).lower() if len(host_tokens) >= 2 else lowered_host
    subdomains_str = ".".join(host_tokens[:-2]).lower() if len(host_tokens) > 2 else ""

    brand_in_domain = any(b in primary_domain for b in BRANDS)
    brand_in_subdomain = any(b in subdomains_str for b in BRANDS)
    brand_in_path = any(b in path_words for b in BRANDS)

    features["brand_in_domain"] = int(brand_in_domain)
    features["brand_in_subdomain"] = int(brand_in_subdomain)
    features["brand_in_path"] = int(brand_in_path)
    features["suspicious_brand_placement"] = int(brand_in_subdomain or brand_in_path)

    # URL Shorteners
    features["contains_shortener"] = int(
        any(lowered_host.endswith(s) for s in SHORTENERS)
    )

    features["char_repeat"] = max(
        (len(m.group(0)) for m in re.finditer(r"(.)\1+", url)),
        default=1
    )

    features["contains_hex_sequence"] = int(
        re.search(r"[0-9a-f]{12,}", lowered) is not None
    )

    features["contains_long_numeric_token"] = int(
        re.search(r"\d{8,}", lowered) is not None
    )

    # Obfuscation score
    obfuscation = 0
    obfuscation += features["nb_percent"]
    obfuscation += features["nb_at"]
    obfuscation += features["contains_hex_sequence"]
    obfuscation += features["contains_long_numeric_token"]
    obfuscation += features["punycode"]
    obfuscation += features["has_ip_address"]

    features["obfuscation_score"] = obfuscation
    return features