
import pandas as pd
import requests
import certifi
from io import StringIO


# --------------------------------------------------
# Collect live phishing URLs
# --------------------------------------------------

def get_live_phishing_urls():
    # OpenPhish public feed hosted on GitHub
    url = "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt"

    response = requests.get(
        url,
        timeout=30,
        verify=certifi.where()
    )

    response.raise_for_status()

    phishing_urls = [
        line.strip()
        for line in response.text.splitlines()
        if line.strip()
    ]

    df_phish = pd.DataFrame(
        phishing_urls,
        columns=["url"]
    )

    df_phish["label"] = 0  # 0 = Phishing

    return df_phish


# --------------------------------------------------
# Collect live legitimate URLs
# --------------------------------------------------

def get_live_legitimate_urls(limit=300):

    # OpenDNS Top Domains List
    url = "https://raw.githubusercontent.com/opendns/public-domain-lists/master/opendns-top-domains.txt"

    response = requests.get(
        url,
        timeout=30,
        verify=certifi.where()
    )

    response.raise_for_status()

    domains = [
        line.strip()
        for line in response.text.splitlines()
        if line.strip()
    ]

    # Remove possible comments/header lines
    domains = [
        domain for domain in domains
        if not domain.startswith("#")
    ]

    # Remove duplicates
    domains = list(dict.fromkeys(domains))

    # Take the requested number of domains
    domains = domains[:limit]

    # Convert domains to URLs
    df_legit = pd.DataFrame({
        "url": ["https://" + domain for domain in domains],
        "label": 1  # 1 = Legitimate
    })

    return df_legit


# --------------------------------------------------
# Collect phishing URLs
# --------------------------------------------------

df_phish = get_live_phishing_urls()

print(
    f"Phishing URLs collected: {len(df_phish)}"
)


# --------------------------------------------------
# Collect the same number of legitimate URLs
# --------------------------------------------------

df_legit = get_live_legitimate_urls(
    limit=len(df_phish)
)

print(
    f"Legitimate URLs collected: {len(df_legit)}"
)


# --------------------------------------------------
# Combine phishing and legitimate URLs
# --------------------------------------------------

live_dataset = pd.concat(
    [df_phish, df_legit],
    ignore_index=True
)


# --------------------------------------------------
# Remove duplicate URLs
# --------------------------------------------------

live_dataset = live_dataset.drop_duplicates(
    subset="url"
).reset_index(drop=True)


# --------------------------------------------------
# Save dataset
# --------------------------------------------------

live_dataset.to_csv(
    "live_validation_dataset.csv",
    index=False
)


# --------------------------------------------------
# Display final information
# --------------------------------------------------

print(
    f"Successfully collected {len(live_dataset)} samples "
    "for live external validation."
)

print("\nClass distribution:")
print(live_dataset["label"].value_counts())

print("\nFirst 5 samples:")
print(live_dataset.head())


