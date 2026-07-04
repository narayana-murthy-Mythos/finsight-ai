import os

import anthropic
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import ai_engine
from sample_data import generate_transactions

load_dotenv()

st.set_page_config(page_title="FinSight AI", page_icon="💡", layout="wide")

st.title("💡 FinSight AI — GenAI Financial Analyst")
st.caption(f"Powered by Claude ({ai_engine.MODEL}) · categorization, anomaly detection, reports & chat")

# -------------------------------------------------
# Sidebar: API key status + data source
# -------------------------------------------------
with st.sidebar:
    st.header("⚙️ Setup")
    if os.getenv("ANTHROPIC_API_KEY"):
        st.success("Anthropic API key loaded")
    else:
        st.error("ANTHROPIC_API_KEY missing — copy .env.example to .env and add your key")

    st.header("📂 Data")
    uploaded = st.file_uploader(
        "Upload transactions CSV",
        type="csv",
        help="Columns: timestamp, description, amount, txn_type (amount negative = money out)",
    )
    if uploaded is not None:
        st.session_state.df = pd.read_csv(uploaded, parse_dates=["timestamp"])
        st.session_state.pop("categorized", None)
        st.session_state.pop("anomalies", None)

    if st.button("🎲 Use sample data (90 days)"):
        st.session_state.df = generate_transactions()
        st.session_state.pop("categorized", None)
        st.session_state.pop("anomalies", None)

if "df" not in st.session_state:
    st.info("⬅️ Upload a transactions CSV or generate sample data to begin.")
    st.stop()

df: pd.DataFrame = st.session_state.df
client = ai_engine.get_client()

# -------------------------------------------------
# Tabs
# -------------------------------------------------
tab_overview, tab_categories, tab_anomalies, tab_report, tab_chat = st.tabs(
    ["📊 Overview", "🏷️ AI Categorization", "🚨 AI Anomaly Detection", "📄 AI Report", "💬 Chat"]
)

# -------------------- OVERVIEW ----------------------
with tab_overview:
    money_in = df.loc[df.amount > 0, "amount"].sum()
    money_out = -df.loc[df.amount < 0, "amount"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", len(df))
    c2.metric("Money In", f"${money_in:,.2f}")
    c3.metric("Money Out", f"${money_out:,.2f}")
    c4.metric("Net", f"${money_in - money_out:,.2f}")

    st.subheader("Daily spending")
    daily = (
        df[df.amount < 0]
        .assign(date=lambda d: pd.to_datetime(d.timestamp).dt.date, spend=lambda d: -d.amount)
        .groupby("date")["spend"]
        .sum()
    )
    st.bar_chart(daily)

    st.subheader("Transactions")
    st.dataframe(df, use_container_width=True)

# -------------------- CATEGORIZATION ----------------------
with tab_categories:
    st.subheader("🏷️ AI Transaction Categorization")
    st.write("Claude assigns each transaction one of "
             f"{len(ai_engine.CATEGORIES)} categories using structured outputs.")

    if st.button("Categorize with Claude", type="primary"):
        with st.spinner("Claude is categorizing your transactions..."):
            try:
                st.session_state.categorized = ai_engine.categorize_transactions(client, df)
            except anthropic.AuthenticationError:
                st.error("Invalid API key — check your .env file.")
            except anthropic.RateLimitError:
                st.error("Rate limited — wait a moment and retry.")
            except anthropic.APIStatusError as e:
                st.error(f"API error ({e.status_code}): {e.message}")

    if "categorized" in st.session_state:
        cat_df = st.session_state.categorized
        spend = (
            cat_df[cat_df.amount < 0]
            .assign(spend=lambda d: -d.amount)
            .groupby("category")["spend"]
            .sum()
            .sort_values(ascending=False)
        )
        col1, col2 = st.columns([1, 2])
        with col1:
            st.subheader("Spend by category")
            st.dataframe(spend.map("${:,.2f}".format), use_container_width=True)
        with col2:
            st.bar_chart(spend)
        st.dataframe(cat_df, use_container_width=True)

# -------------------- ANOMALIES ----------------------
with tab_anomalies:
    st.subheader("🚨 AI Anomaly Detection")
    st.write("Claude reviews the full history for duplicate charges, odd-hour "
             "activity, spending spikes, card-testing bursts, and suspicious transfers.")

    if st.button("Scan for anomalies", type="primary"):
        with st.spinner("Claude is reviewing your transactions..."):
            try:
                st.session_state.anomalies = ai_engine.detect_anomalies(client, df)
            except anthropic.AuthenticationError:
                st.error("Invalid API key — check your .env file.")
            except anthropic.APIStatusError as e:
                st.error(f"API error ({e.status_code}): {e.message}")

    if "anomalies" in st.session_state:
        anomalies = st.session_state.anomalies
        if not anomalies:
            st.success("No anomalies found.")
        else:
            severity_icon = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟡"}
            for a in sorted(anomalies, key=lambda x: ["HIGH", "MEDIUM", "LOW"].index(x.severity)):
                row = df.iloc[a.row_id] if a.row_id < len(df) else None
                with st.expander(
                    f"{severity_icon.get(a.severity, '⚪')} {a.severity} — {a.rule}"
                    + (f" · {row.description} (${abs(row.amount):,.2f})" if row is not None else "")
                ):
                    st.write(a.explanation)
                    if row is not None:
                        st.code(str(row.to_dict()))

# -------------------- REPORT ----------------------
with tab_report:
    st.subheader("📄 AI Financial Health Report")
    if st.button("Generate report", type="primary"):
        try:
            st.write_stream(ai_engine.report_stream(client, df))
        except anthropic.AuthenticationError:
            st.error("Invalid API key — check your .env file.")
        except anthropic.APIStatusError as e:
            st.error(f"API error ({e.status_code}): {e.message}")

# -------------------- CHAT ----------------------
with tab_chat:
    st.subheader("💬 Chat with your transactions")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("e.g. How much did I spend on dining last month?"):
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                answer = st.write_stream(
                    ai_engine.chat_stream(client, df, st.session_state.chat_history)
                )
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
            except anthropic.AuthenticationError:
                st.error("Invalid API key — check your .env file.")
            except anthropic.APIStatusError as e:
                st.error(f"API error ({e.status_code}): {e.message}")
