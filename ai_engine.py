"""Claude-powered analysis engine for FinSight AI.

All LLM calls go through the official Anthropic SDK. The transaction data is
embedded in a cached system block so repeated questions reuse the prompt cache.
"""

from typing import List

import anthropic
import pandas as pd
from pydantic import BaseModel

MODEL = "claude-opus-4-8"

# Rows of transaction data sent to the model as context
MAX_CONTEXT_ROWS = 400

CATEGORIES = [
    "Groceries", "Dining", "Transport", "Utilities", "Rent/Mortgage",
    "Entertainment", "Shopping", "Healthcare", "Travel", "Income",
    "Transfers", "Fees", "Other",
]


class CategorizedTransaction(BaseModel):
    row_id: int
    category: str


class CategorizationResult(BaseModel):
    transactions: List[CategorizedTransaction]


class Anomaly(BaseModel):
    row_id: int
    severity: str  # LOW / MEDIUM / HIGH
    rule: str      # short name, e.g. "DUPLICATE_CHARGE"
    explanation: str


class AnomalyResult(BaseModel):
    anomalies: List[Anomaly]


def get_client() -> anthropic.Anthropic:
    """Reads ANTHROPIC_API_KEY from the environment (loaded from .env)."""
    return anthropic.Anthropic()


def _transactions_csv(df: pd.DataFrame) -> str:
    return df.head(MAX_CONTEXT_ROWS).to_csv(index_label="row_id")


def _data_system_blocks(df: pd.DataFrame) -> list:
    """System prompt with the transaction data in a cached block."""
    return [
        {
            "type": "text",
            "text": (
                "You are FinSight, an expert personal-finance analyst. "
                "You analyze the user's bank transactions and answer with "
                "specific numbers computed from the data. Amounts are in USD; "
                "negative amounts are money out, positive amounts are money in."
            ),
        },
        {
            "type": "text",
            "text": f"<transactions>\n{_transactions_csv(df)}\n</transactions>",
            "cache_control": {"type": "ephemeral"},
        },
    ]


def categorize_transactions(client: anthropic.Anthropic, df: pd.DataFrame) -> pd.DataFrame:
    """Assign a spending category to every transaction via structured outputs."""
    response = client.messages.parse(
        model=MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        system=(
            "You categorize bank transactions. Assign exactly one category to "
            f"every row_id, chosen from: {', '.join(CATEGORIES)}. "
            "Use the description, amount sign, and transaction type as evidence."
        ),
        messages=[{
            "role": "user",
            "content": (
                "Categorize every transaction below. Return one entry per row_id.\n\n"
                + _transactions_csv(df)
            ),
        }],
        output_format=CategorizationResult,
    )

    result: CategorizationResult = response.parsed_output
    mapping = {t.row_id: t.category for t in result.transactions}
    out = df.copy()
    out["category"] = [mapping.get(i, "Other") for i in range(len(out))]
    return out


def detect_anomalies(client: anthropic.Anthropic, df: pd.DataFrame) -> List[Anomaly]:
    """Find suspicious or unusual transactions with explanations."""
    response = client.messages.parse(
        model=MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        system=(
            "You are a fraud and anomaly analyst reviewing personal bank "
            "transactions. Flag transactions that look anomalous: unusually "
            "large amounts vs the account's typical spend, duplicate charges, "
            "odd-hour activity, rapid bursts of transactions, suspicious "
            "merchants, or round-number transfers. For each finding give a "
            "severity (LOW, MEDIUM, HIGH), a short rule name in "
            "UPPER_SNAKE_CASE, and a one-sentence explanation grounded in the "
            "data. Only flag genuinely unusual rows — an empty list is a "
            "valid answer."
        ),
        messages=[{
            "role": "user",
            "content": "Review these transactions:\n\n" + _transactions_csv(df),
        }],
        output_format=AnomalyResult,
    )
    return response.parsed_output.anomalies


def chat_stream(client: anthropic.Anthropic, df: pd.DataFrame, history: list):
    """Stream an answer to a chat question about the data.

    `history` is a list of {"role": "user"|"assistant", "content": str}.
    Yields text chunks.
    """
    with client.messages.stream(
        model=MODEL,
        max_tokens=64000,
        thinking={"type": "adaptive"},
        system=_data_system_blocks(df),
        messages=history,
    ) as stream:
        for text in stream.text_stream:
            yield text


def report_stream(client: anthropic.Anthropic, df: pd.DataFrame):
    """Stream a markdown financial health report. Yields text chunks."""
    with client.messages.stream(
        model=MODEL,
        max_tokens=64000,
        thinking={"type": "adaptive"},
        system=_data_system_blocks(df),
        messages=[{
            "role": "user",
            "content": (
                "Write a financial health report in markdown with these "
                "sections: Executive Summary, Income vs Spending, Top Spending "
                "Categories, Notable Patterns & Risks, and 3-5 Actionable "
                "Recommendations. Use specific figures computed from the "
                "transactions. Keep it under 600 words."
            ),
        }],
    ) as stream:
        for text in stream.text_stream:
            yield text
