# streamlit_app_with_auth.py

import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Chatbot", layout="wide")

st.title("📊 Market Research RAG Chatbot")

# ============================
# SESSION STATE
# ============================
if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "token" not in st.session_state:
    st.session_state.token = None

if "chat" not in st.session_state:
    st.session_state.chat = []

# ============================
# SIDEBAR AUTH
# ============================
with st.sidebar:
    st.header("🔐 Authentication")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    # ------------------------
    # REGISTER
    # ------------------------
    if st.button("Register"):
        if not username or not password:
            st.warning("Enter username & password")
        else:
            try:
                res = requests.post(
                    f"{API_URL}/register",
                    json={
                        "username": username,
                        "password": password
                    }
                )

                if res.status_code == 200:
                    st.success("✅ Registered successfully")
                else:
                    st.error(f"{res.status_code} - {res.text}")

            except requests.exceptions.ConnectionError:
                st.error("⚠️ Cannot connect to backend")
            except Exception as e:
                st.error(f"⚠️ Error: {e}")

    # ------------------------
    # LOGIN
    # ------------------------
    if st.button("Login"):
        if not username or not password:
            st.warning("Enter username & password")
        else:
            try:
                res = requests.post(
                    f"{API_URL}/login",
                    json={
                        "username": username,
                        "password": password
                    }
                )

                if res.status_code == 200:
                    data = res.json()

                    # ✅ SAVE BOTH
                    st.session_state.session_id = data.get("session_id")
                    st.session_state.token = data.get("access_token")

                    if st.session_state.token:
                        st.success("✅ Logged in successfully")
                    else:
                        st.error("❌ Token missing in response")

                else:
                    st.error(f"{res.status_code} - {res.text}")

            except requests.exceptions.ConnectionError:
                st.error("⚠️ Cannot connect to backend")
            except Exception as e:
                st.error(f"⚠️ Error: {e}")

    st.divider()

    # ------------------------
    # SESSION INFO
    # ------------------------
    if st.session_state.session_id:
        st.markdown(f"**Session ID:** `{st.session_state.session_id}`")

        # DEBUG (remove later)
        st.write("Token:", st.session_state.token)

        if st.button("🚪 Logout"):
            st.session_state.session_id = None
            st.session_state.token = None
            st.session_state.chat = []
            st.rerun()

        if st.button("🧹 Clear Chat"):
            st.session_state.chat = []
            st.rerun()

# ============================
# CHAT DISPLAY
# ============================
st.subheader("💬 Chat")

for role, msg in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(msg)

# ============================
# CHAT INPUT
# ============================
query = st.chat_input("Ask about market reports...")

if query:
    if not st.session_state.session_id or not st.session_state.token:
        st.warning("⚠️ Please login first")
    else:
        # ------------------------
        # USER MESSAGE
        # ------------------------
        st.session_state.chat.append(("user", query))

        with st.chat_message("user"):
            st.markdown(query)

        # ------------------------
        # BOT RESPONSE
        # ------------------------
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    headers = {
                        "Authorization": f"Bearer {st.session_state.token}"
                    }

                    res = requests.post(
                        f"{API_URL}/ask",
                        json={
                            "query": query,
                            "session_id": st.session_state.session_id
                        },
                        headers=headers,
                        timeout=60
                    )

                    if res.status_code == 200:
                        answer = res.json().get("answer", "No answer returned")

                    elif res.status_code == 401:
                        answer = "❌ Unauthorized. Please login again."

                    else:
                        answer = f"❌ Error {res.status_code}: {res.text}"

                except requests.exceptions.ConnectionError:
                    answer = "⚠️ Cannot connect to backend"
                except requests.exceptions.Timeout:
                    answer = "⏳ Request timed out"
                except Exception as e:
                    answer = f"⚠️ Error: {e}"

                st.markdown(answer)

        # ------------------------
        # SAVE BOT RESPONSE
        # ------------------------
        st.session_state.chat.append(("assistant", answer))