# FinSight AI

An AI financial analyst built with the Anthropic Claude API and Streamlit. Upload your bank transactions (or generate sample data) and the app categorizes your spending, flags suspicious activity, writes a financial health report, and answers questions about your money in plain English.

## Features

- **Transaction categorization** - Claude assigns each transaction one of 13 spending categories. Uses structured outputs with Pydantic schemas, so the response is always valid JSON.
- **Anomaly detection** - reviews the full history for duplicate charges, odd-hour withdrawals, spending spikes, card-testing bursts, and suspicious transfers. Each finding comes with a severity level and a one-line explanation of why it looks wrong.
- **Financial health report** - income vs spending, top categories, notable risks, and concrete recommendations, streamed into the page as it's written.
- **Chat with your data** - ask things like "how much did I spend on dining last month?" and get answers computed from your actual transactions. The transaction context is cached between questions to keep responses fast and cheap.

## How It Works

```
CSV upload / sample generator
    -> pandas DataFrame
    -> Streamlit UI
    -> ai_engine.py (Anthropic SDK)
        - structured outputs for categorization and anomalies
        - streaming for report and chat
        - prompt caching on the transaction context
```

The model is `claude-opus-4-8` with adaptive thinking enabled for the analysis calls.

## Project Structure

```
finsight-ai/
    app.py            Streamlit UI (overview, categorization, anomalies, report, chat)
    ai_engine.py      all Claude API calls
    sample_data.py    90-day transaction generator with planted anomalies
    .env.example      copy to .env and add your API key
    requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY (get one at platform.claude.com)

streamlit run app.py
```

Click "Use sample data" in the sidebar to try it without your own CSV. The generator plants a duplicate charge, a 3 AM ATM withdrawal, a suspicious $2,000 transfer, and a burst of small international charges for the anomaly detector to find.

## CSV Format

| Column      | Type     | Notes                                     |
| ----------- | -------- | ----------------------------------------- |
| timestamp   | datetime | Transaction time                          |
| description | text     | Merchant / memo                           |
| amount      | number   | Negative = money out, positive = money in |
| txn_type    | text     | POS / ATM / ONLINE / ACH / TRANSFER / DEPOSIT |

## Ideas for Later

- Tool use so Claude can run pandas queries for exact analytics on large datasets
- Batch API for cheap overnight re-categorization
- PDF bank statement ingestion
- Budget goals with AI coaching
