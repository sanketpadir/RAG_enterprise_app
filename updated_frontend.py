import streamlit as st
import requests
import uuid

st.set_page_config(page_title="RAG Chatbot", layout="wide")

st.title("📊 Market Research RAG Chatbot")

# SESSION
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# CHAT HISTORY
if "messages" not in st.session_state:
    st.session_state.messages = []

# DISPLAY HISTORY
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# INPUT
query = st.chat_input("Ask your question...")

if query:
    # USER MESSAGE
    st.chat_message("user").write(query)
    st.session_state.messages.append({"role": "user", "content": query})

    # PLACEHOLDER
    response_placeholder = st.chat_message("assistant").empty()
    response_placeholder.markdown("⏳ Getting answer...")

    try:
        # API CALL (use /chat endpoint, not /chat-stream)
        response = requests.post(
            "http://127.0.0.1:8000/chat",
            json={
                "query": query,
                "session_id": st.session_state.session_id
            },
            timeout=30
        )
        
        if response.status_code == 200:
            answer = response.json()["answer"]
            response_placeholder.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        else:
            response_placeholder.error(f"❌ API Error: {response.status_code}")
            
    except requests.exceptions.ConnectionError:
        response_placeholder.error(
            "❌ Cannot connect to backend API!\n\n"
            "Make sure to run in another terminal:\n"
            "`python updated_backend.py`"
        )
    except Exception as e:
        response_placeholder.error(f"❌ Error: {str(e)}")