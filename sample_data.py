"""Generate realistic sample bank transactions for demoing FinSight AI.

Includes a few deliberately anomalous rows (duplicate charge, odd-hour large
withdrawal, suspicious round transfer) so the AI anomaly detector has
something to find.
"""

import random
from datetime import datetime, timedelta

import pandas as pd

MERCHANTS = {
    "Groceries": ["Whole Foods", "Trader Joe's", "Safeway", "Costco"],
    "Dining": ["Chipotle", "Starbucks", "Olive Garden", "DoorDash", "Local Diner"],
    "Transport": ["Uber", "Shell Gas", "Chevron", "BART Transit"],
    "Utilities": ["PG&E Electric", "Comcast Internet", "T-Mobile"],
    "Entertainment": ["Netflix", "Spotify", "AMC Theatres", "Steam Games"],
    "Shopping": ["Amazon", "Target", "Best Buy", "Nike Store"],
    "Healthcare": ["CVS Pharmacy", "Kaiser Copay"],
}

AMOUNT_RANGES = {
    "Groceries": (30, 180),
    "Dining": (8, 65),
    "Transport": (10, 70),
    "Utilities": (40, 160),
    "Entertainment": (10, 45),
    "Shopping": (15, 250),
    "Healthcare": (10, 90),
}


def generate_transactions(days: int = 90, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    rows = []
    end = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=days)

    # Biweekly salary
    d = start
    while d <= end:
        rows.append((d.replace(hour=9), "ACME Corp Payroll", 3250.00, "DEPOSIT"))
        d += timedelta(days=14)

    # Monthly rent
    d = start.replace(day=1) + timedelta(days=31)
    for _ in range(days // 30):
        rows.append((d.replace(day=1, hour=8), "Sunrise Apartments Rent", -1850.00, "ACH"))
        d += timedelta(days=31)

    # Everyday spending
    d = start
    while d <= end:
        for _ in range(random.randint(1, 4)):
            cat = random.choice(list(MERCHANTS))
            lo, hi = AMOUNT_RANGES[cat]
            rows.append((
                d.replace(hour=random.randint(8, 21), minute=random.randint(0, 59)),
                random.choice(MERCHANTS[cat]),
                -round(random.uniform(lo, hi), 2),
                random.choice(["POS", "POS", "ONLINE"]),
            ))
        d += timedelta(days=1)

    # --- Injected anomalies ---
    mid = start + timedelta(days=days // 2)
    # Duplicate charge, same merchant/amount minutes apart
    rows.append((mid.replace(hour=14, minute=3), "Best Buy", -899.99, "POS"))
    rows.append((mid.replace(hour=14, minute=7), "Best Buy", -899.99, "POS"))
    # 3 AM large ATM withdrawal
    rows.append((mid.replace(hour=3, minute=12) + timedelta(days=5), "ATM Withdrawal", -800.00, "ATM"))
    # Suspicious round-number transfer to unknown party
    rows.append((mid.replace(hour=23, minute=48) + timedelta(days=9), "Transfer to UNKNWN-7734", -2000.00, "TRANSFER"))
    # Burst of small online charges in one hour (card testing pattern)
    burst = mid + timedelta(days=12)
    for i in range(4):
        rows.append((burst.replace(hour=2, minute=5 + i * 7), "INTL-WEB-PAY LTD", -4.99, "ONLINE"))

    df = pd.DataFrame(rows, columns=["timestamp", "description", "amount", "txn_type"])
    return df.sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    df = generate_transactions()
    df.to_csv("sample_transactions.csv", index=False)
    print(f"Wrote {len(df)} transactions to sample_transactions.csv")
