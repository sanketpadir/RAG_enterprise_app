import redis
import json
import mysql.connector
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from sentence_transformers import CrossEncoder

# Redis connection
try:
    redis_client = redis.Redis(
        host="localhost",
        port=6379,
        decode_responses=True,
        socket_connect_timeout=5
    )
    redis_client.ping()
    print("✅ Redis connected")
except redis.exceptions.ConnectionError:
    print("❌ Redis not running!")
    print("Start Redis with: redis-server")
    print("Or install Memurai: https://www.memurai.com/")
    exit(1)

def get_session_id():
    print("\n=== USER LOGIN ===")
    username = input("Username: ").strip()
    
    # Register user if new
    if not redis_client.exists(f"user:{username}"):
        print(f"✅ New user '{username}' registered")
        redis_client.set(f"user:{username}", json.dumps({
            "created": str(__import__('datetime').datetime.now()),
            "sessions": []
        }))
    
    # Create new session with timestamp
    import uuid
    session_id = f"{username}:{uuid.uuid4().hex[:8]}"
    
    # Track session
    user_data = json.loads(redis_client.get(f"user:{username}"))
    user_data["sessions"].append(session_id)
    redis_client.set(f"user:{username}", json.dumps(user_data))
    
    print(f"✅ Session created: {session_id}\n")
    return session_id, username

def get_cache(query, session_id):
    # Cache is now per-user
    return redis_client.get(f"cache:{session_id}:{query}")

def set_cache(query, response, session_id):
    # Cache is now per-user with 1 hr TTL
    redis_client.setex(f"cache:{session_id}:{query}", 3600, response)
    
def get_chat_history(session_id):
    history = redis_client.get(f"history:{session_id}")
    return json.loads(history) if history else []

def save_chat_history(session_id, history):
    redis_client.set(f"history:{session_id}", json.dumps(history))

def list_user_sessions(username):
    if redis_client.exists(f"user:{username}"):
        user_data = json.loads(redis_client.get(f"user:{username}"))
        return user_data.get("sessions", [])
    return []
    
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en",
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-4-v2")

llm = ChatOllama(
    model="mistral",
    temperature=0
)

conn = mysql.connector.connect(
    host="127.0.0.1",
    user="sanket",
    password="Sanketp@123",
    database="RAG_data"
)

cursor = conn.cursor(dictionary=True)

def extract_filters(query):
    filters = {}
    q = query.lower()

    year_match = re.search(r"\b(20\d{2})\b", q)
    if year_match:
        filters["publish_year"] = int(year_match.group(1))

    return filters

def get_filtered_report_ids(filters):
    if not filters:
        return None

    query = "SELECT id FROM reports WHERE 1=1"
    params = []

    if "publish_year" in filters:
        query += " AND publish_year = %s"
        params.append(filters["publish_year"])

    if not params:
        return None

    cursor.execute(query, tuple(params))
    results = cursor.fetchall()

    return [str(r["id"]) for r in results] if results else None

def hybrid_retrieval(query):
    filters = extract_filters(query)
    report_ids = get_filtered_report_ids(filters)

    docs = vectorstore.similarity_search(query, k=10)

    if report_ids:
        docs = [
            d for d in docs
            if str(d.metadata.get("report_id")) in report_ids
        ]

    if not docs:
        docs = vectorstore.similarity_search(query, k=10)

    return docs

def rerank_documents(query, docs, top_k=3):
    pairs = [(query, d.page_content[:500]) for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    return [d for d, _ in ranked[:top_k]]

def format_docs(docs):
    return "\n\n".join(
        f"{d.metadata.get('title','')}:\n{d.page_content[:400]}"
        for d in docs
    )
    
def get_context(query):
    docs = hybrid_retrieval(query)
    docs = rerank_documents(query, docs)
    return format_docs(docs)

prompt = ChatPromptTemplate.from_template("""
You are a market research expert.

Chat History:
{history}

Context:
{context}

Question:
{question}

Answer clearly.
If not found, say "Not available in data".
""")

def ask_question(query, session_id):

    # 🔥 CACHE CHECK (per-user)
    cached = get_cache(query, session_id)
    if cached:
        print("⚡ Cache hit")
        return cached

    # 🔥 MEMORY
    history = get_chat_history(session_id)
    history_text = "\n".join(history[-6:])

    # 🔥 CONTEXT
    context = get_context(query)

    # 🔥 LLM CALL
    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({
        "history": history_text,
        "context": context,
        "question": query
    })

    # 🔥 SAVE CACHE (per-user)
    set_cache(query, response, session_id)

    # 🔥 SAVE MEMORY
    history.append(f"User: {query}")
    history.append(f"Assistant: {response}")
    save_chat_history(session_id, history)

    return response

session_id, username = get_session_id()

print(f"\n👤 Logged in as: {username}")
print(f"📌 Session: {session_id}\n")

while True:
    query = input("\nAsk: ").strip()

    if query.lower() == "exit":
        print(f"\n👋 Goodbye {username}!")
        break
    
    if query.lower() == "sessions":
        sessions = list_user_sessions(username)
        print(f"\n📋 Your sessions:")
        for s in sessions:
            print(f"  - {s}")
        continue
    
    if not query:
        continue

    answer = ask_question(query, session_id)

    print(f"\n✍️ Answer: {answer}")