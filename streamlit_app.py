# streamlit_app.py

import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Chatbot", layout="wide")

st.title("📊 Market Research RAG Chatbot")

# ----------------------------
# SESSION STATE
# ----------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "chat" not in st.session_state:
    st.session_state.chat = []

if "loading" not in st.session_state:
    st.session_state.loading = False


# ----------------------------
# SIDEBAR (LOGIN + INFO)
# ----------------------------
with st.sidebar:
    st.header("🔐 Login")

    username = st.text_input("Username")

    if st.button("Start Session"):
        if username.strip() == "":
            st.warning("Enter username")
        else:
            try:
                res = requests.post(f"{API_URL}/login", json={"username": username})
                if res.status_code == 200:
                    st.session_state.session_id = res.json()["session_id"]
                    st.success("✅ Session Created")
                else:
                    st.error("Login failed")
            except:
                st.error("⚠️ Backend not reachable")

    st.divider()

    if st.session_state.session_id:
        st.markdown(f"**Session:** `{st.session_state.session_id}`")

        if st.button("🧹 Clear Chat"):
            st.session_state.chat = []
            st.rerun()


# ----------------------------
# CHAT DISPLAY (BUBBLES)
# ----------------------------
st.subheader("💬 Chat")

chat_container = st.container()

with chat_container:
    for role, msg in st.session_state.chat:
        if role == "user":
            with st.chat_message("user"):
                st.markdown(msg)
        else:
            with st.chat_message("assistant"):
                st.markdown(msg)


# ----------------------------
# CHAT INPUT (ENTER SUPPORT)
# ----------------------------
query = st.chat_input("Ask about market reports...")

if query:
    if not st.session_state.session_id:
        st.warning("⚠️ Please login first")
    else:
        # Add user message
        st.session_state.chat.append(("user", query))

        # Display immediately
        with st.chat_message("user"):
            st.markdown(query)

        # Bot response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    res = requests.post(
                        f"{API_URL}/ask",
                        json={
                            "query": query,
                            "session_id": st.session_state.session_id
                        },
                        timeout=60
                    )

                    if res.status_code == 200:
                        answer = res.json()["answer"]
                    else:
                        answer = "❌ Backend error"

                except requests.exceptions.ConnectionError:
                    answer = "⚠️ Cannot connect to backend"
                except requests.exceptions.Timeout:
                    answer = "⏳ Request timed out"

                st.markdown(answer)

        # Save response
        st.session_state.chat.append(("bot", answer))