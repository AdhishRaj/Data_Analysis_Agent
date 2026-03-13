import streamlit as st
import pandas as pd
from openai import OpenAI

GROQ_API_KEY = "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"

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

st.set_page_config(
    page_title="Data Analysis Agent",
    page_icon="⚡",
    layout="centered"
)

st.title("⚡ Data Analysis Agent")
st.write("Upload a CSV file and ask questions about your data in plain English.")

uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])


def ask_llm(question, df):

    data_text = df.head(25).to_string(index=False)

    prompt = f"""
You are a professional data analyst.

Dataset Information:
Rows: {df.shape[0]}
Columns: {df.shape[1]}
Column names: {", ".join(df.columns.tolist())}

Here are the first 25 rows:
{data_text}

User question:
{question}

Give a clear and concise data analysis answer.
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.success(f"✅ Loaded **{uploaded_file.name}** — {df.shape[0]} rows × {df.shape[1]} columns")

    
    with st.expander("👀 Preview Data (first 5 rows)", expanded=True):
        st.dataframe(df.head())

    
    with st.expander("📊 Basic Statistics"):
        st.dataframe(df.describe())

    st.divider()
    st.subheader("💬 Ask the Agent")

    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    
    st.write("**Quick questions:**")

    col1, col2, col3, col4 = st.columns(4)
    suggestion = None

    if col1.button("Summarize"):
        suggestion = "Summarize this dataset and give key insights"

    if col2.button("Missing values"):
        suggestion = "Are there any missing values in this dataset?"

    if col3.button("Trends"):
        suggestion = "What patterns or trends exist in this dataset?"

    if col4.button("Top values"):
        suggestion = "Show the highest values or important numbers"

    
    user_question = st.chat_input("Ask anything about your data...")

    question = suggestion or user_question

    if question:

        with st.chat_message("user"):
            st.markdown(question)

        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("assistant"):

            with st.spinner("Analyzing data..."):

                try:
                    answer = ask_llm(question, df)
                    st.markdown(answer)

                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

    
    if st.session_state.messages:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()

else:

    st.info("👆 Upload a CSV file above to get started!")

    st.write("**Example questions:**")

    st.markdown("""
- Summarize this dataset
- What is the average of a column?
- Which row has the highest value?
- Are there any missing values?
- What patterns exist in this data?
- What are the top 5 values?
- Is there correlation between columns?
- Give a full analysis of the dataset
""")