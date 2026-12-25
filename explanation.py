FEATURE_MAP = {
    # -------------------------
    # URL Length
    # -------------------------
    "url_length": {
        "phishing": lambda v: "The URL is unusually long.",
        "legitimate": lambda v: "The URL length appears typical."
    },
    "hostname_length": {
        "phishing": lambda v: "The domain name is unusually long.",
        "legitimate": lambda v: "The domain name has a typical length."
    },
    "path_length": {
        "phishing": lambda v: "The URL path is unusually long.",
        "legitimate": lambda v: "The URL path has a typical length."
    },
    "query_length": {
        "phishing": lambda v: "The query parameters string is unusually long.",
        "legitimate": lambda v: "The query parameters length appears typical."
    },

    # -------------------------
    # Structure
    # -------------------------
    "num_subdomains": {
        "phishing": lambda v: f"The URL contains multiple subdomains ({int(v)}).",
        "legitimate": lambda v: "The URL does not contain an unusual number of subdomains."
    },
    "subdomain_depth": {
        "phishing": lambda v: "The URL contains several subdomain levels.",
        "legitimate": lambda v: "The subdomain structure appears typical."
    },
    "path_depth": {
        "phishing": lambda v: "The URL contains several path levels.",
        "legitimate": lambda v: "The URL path structure appears typical."
    },
    "parameter_count": {
        "phishing": lambda v: f"The URL contains multiple parameters ({int(v)}).",
        "legitimate": lambda v: "The URL does not contain an unusual number of parameters."
    },

    # -------------------------
    # Character Statistics
    # -------------------------
    "digit_count": {
        "phishing": lambda v: f"The URL contains an unusual number of digits ({int(v)}).",
        "legitimate": lambda v: "The number of digits in the URL appears typical."
    },
    "digit_ratio_url": {
        "phishing": lambda v: f"Numbers make up a high percentage of the URL ({v:.1%}).",
        "legitimate": lambda v: "The ratio of numeric content in the URL appears typical."
    },
    "uppercase_ratio": {
        "phishing": lambda v: f"The URL contains unusual capitalization ({v:.1%}).",
        "legitimate": lambda v: "The capitalization in the URL appears typical."
    },
    "nb_dots": {
        "phishing": lambda v: f"The URL contains multiple dots ({int(v)}).",
        "legitimate": lambda v: "The number of dots in the URL appears typical."
    },
    "nb_hyphens": {
        "phishing": lambda v: f"The URL contains multiple hyphens ({int(v)}).",
        "legitimate": lambda v: "The number of hyphens in the URL appears typical."
    },
    "nb_at": {
        "phishing": lambda v: "An '@' symbol appears in the URL, which can be used to trick users.",
        "legitimate": lambda v: "The URL does not contain an '@' symbol."
    },
    "nb_percent": {
        "phishing": lambda v: "The URL contains encoded characters (%).",
        "legitimate": lambda v: "The URL does not contain an unusual amount of encoded text."
    },

    # -------------------------
    # Domain & Host Characteristics
    # -------------------------
    "uses_https": {
        "phishing": lambda v: "The URL uses HTTPS, but this alone does not guarantee safety.",
        "legitimate": lambda v: "The URL uses HTTPS, providing an encrypted connection."
    },
    "has_www": {
        "phishing": lambda v: "The domain does not start with standard 'www'.",
        "legitimate": lambda v: "The domain starts with standard 'www'."
    },
    "has_ip_address": {
        "phishing": lambda v: "The URL uses an IP address instead of a standard domain name.",
        "legitimate": lambda v: "The URL uses a standard domain name rather than an IP address."
    },
    "has_port": {
        "phishing": lambda v: "The URL connects via a non-standard custom network port.",
        "legitimate": lambda v: "The URL does not use a custom network port."
    },
    "punycode": {
        "phishing": lambda v: "The domain uses special character encoding (Punycode), often used in spoofing.",
        "legitimate": lambda v: "The domain does not use Punycode character encoding."
    },
    "hostname_entropy": {
        "phishing": lambda v: "The domain has a highly random character pattern.",
        "legitimate": lambda v: "The domain character pattern appears typical."
    },
    "url_entropy": {
        "phishing": lambda v: "The entire URL exhibits a highly random character pattern.",
        "legitimate": lambda v: "The overall URL character pattern appears typical."
    },
    "path_entropy": {
        "phishing": lambda v: "The URL path exhibits a highly random character pattern.",
        "legitimate": lambda v: "The URL path character pattern appears typical."
    },

    # -------------------------
    # Tokens & Indicators
    # -------------------------
    "token_count": {
        "phishing": lambda v: f"The URL is split into many separate word tokens ({int(v)}).",
        "legitimate": lambda v: "The number of URL tokens appears typical."
    },
    "longest_token_length": {
        "phishing": lambda v: f"The URL contains a very long text token ({int(v)} characters).",
        "legitimate": lambda v: "The token length in the URL appears typical."
    },
    "average_token_length": {
        "phishing": lambda v: f"The average length of URL tokens is unusually high ({v:.1f}).",
        "legitimate": lambda v: "The average token length appears typical."
    },

    # -------------------------
    # Phishing Indicators & Brands
    # -------------------------
    "phishing_keyword_count": {
        "phishing": lambda v: f"Phishing-related keywords were detected in the URL ({int(v)} found).",
        "legitimate": lambda v: "No suspicious phishing keywords were detected."
    },
    "contains_shortener": {
        "phishing": lambda v: "The link uses a URL shortening service to hide its real destination.",
        "legitimate": lambda v: "The URL does not use a shortening service."
    },
    "is_suspicious_tld": {
        "phishing": lambda v: "The domain ending (TLD) is frequently associated with high-risk websites.",
        "legitimate": lambda v: "The domain ending (TLD) is standard and common."
    },
    "brand_in_domain": {
        "phishing": lambda v: "A known brand name appears in the domain name.",
        "legitimate": lambda v: "No unexpected brand name was found in the domain."
    },
    "brand_in_subdomain": {
        "phishing": lambda v: "A known brand name appears inside a subdomain.",
        "legitimate": lambda v: "No unexpected brand name was found in the subdomain."
    },
    "brand_in_path": {
        "phishing": lambda v: "A known brand name appears in the URL path.",
        "legitimate": lambda v: "No unexpected brand name was found in the URL path."
    },
    "suspicious_brand_placement": {
        "phishing": lambda v: "A brand name appears in an unusual position within the URL.",
        "legitimate": lambda v: "No suspicious brand placement was detected."
    },

    # -------------------------
    # Obfuscation
    # -------------------------
    "contains_hex_sequence": {
        "phishing": lambda v: "The URL contains hexadecimal encoded strings.",
        "legitimate": lambda v: "No unusual hexadecimal text was detected."
    },
    "contains_long_numeric_token": {
        "phishing": lambda v: "The URL contains an unusually long string of numbers.",
        "legitimate": lambda v: "No unusually long number sequence was detected."
    },
    "char_repeat": {
        "phishing": lambda v: f"Characters are repeated excessively in sequence ({int(v)} times).",
        "legitimate": lambda v: "No excessive character repetition detected."
    },
    "obfuscation_score": {
        "phishing": lambda v: f"The URL exhibits high formatting obfuscation (score: {int(v)}).",
        "legitimate": lambda v: "The URL does not show significant obfuscation."
    },
    "double_slash_after_scheme": {
        "phishing": lambda v: "Extra '//' characters appear inside the URL path.",
        "legitimate": lambda v: "The URL path structure appears typical."
    }
}


def format_feature_explanation(feature_name, feature_value, shap_value):
    """
    Format individual SHAP feature explanations using direction-specific messaging.
    Negative SHAP -> pushes prediction toward phishing.
    Positive SHAP -> pushes prediction toward legitimate.
    """
    phishing_driver = shap_value < 0
    direction = "phishing" if phishing_driver else "legitimate"

    if feature_name in FEATURE_MAP and direction in FEATURE_MAP[feature_name]:
        sentence = FEATURE_MAP[feature_name][direction](feature_value)
    else:
        readable_name = feature_name.replace("_", " ").title()
        sentence = f"{readable_name}: {feature_value}"

    if phishing_driver:
        return f"{sentence} (Increased phishing risk score)"
    else:
        return f"{sentence} (Supported legitimate classification)"


def generate_shap_explanations(top_features):
    explanations = []

    for item in top_features:
        # Standardize key retrieval safely
        feature_name = item.get("feature_name") or item.get("feature")
        feature_value = item.get("feature_value", 0)
        shap_value = item.get("shap_value", 0.0)

        if not feature_name:
            continue

        direction = "phishing" if shap_value < 0 else "legitimate"

        # Safe fallback: retrieve custom sentence if exists, otherwise generate default
        if feature_name in FEATURE_MAP and direction in FEATURE_MAP[feature_name]:
            explanation = FEATURE_MAP[feature_name][direction](feature_value)
        else:
            readable_name = feature_name.replace("_", " ").title()
            explanation = f"{readable_name} value is {feature_value}."

        explanations.append(explanation)

    return explanations