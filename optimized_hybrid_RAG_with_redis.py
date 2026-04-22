# ================================
# IMPORTS
# ================================
import redis
import json
import mysql.connector
import re
import os
import uuid
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from sentence_transformers import CrossEncoder


# ================================
# REDIS CONNECTION
# ================================
redis_client = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True
)

redis_client.ping()
print("✅ Redis connected")


# ================================
# CONFIG
# ================================
CACHE_TTL = 3600        # 1 hour
MEMORY_TTL = 86400      # 1 day
MAX_HISTORY = 10


# ================================
# CACHE (SESSION-AWARE FOR MULTI-USER)
# ================================
def normalize_query(query):
    return query.lower().strip()


def get_cache(query, session_id):
    # Per-user cache key
    return redis_client.get(f"cache:{session_id}:{normalize_query(query)}")


def set_cache(query, response, session_id):
    # Per-user cache with 1 hour TTL
    redis_client.setex(
        f"cache:{session_id}:{normalize_query(query)}",
        CACHE_TTL,
        response
    )


# ================================
# MEMORY (SESSION BASED)
# ================================
def get_chat_history(session_id):
    history = redis_client.get(f"history:{session_id}")
    return json.loads(history) if history else []


def save_chat_history(session_id, history):
    trimmed = history[-MAX_HISTORY:]
    redis_client.setex(
        f"history:{session_id}",
        MEMORY_TTL,
        json.dumps(trimmed)
    )


# ================================
# USER SESSION
# ================================
def get_session():
    print("\n=== USER LOGIN ===")
    username = input("Username: ").strip()

    user_key = f"user:{username}"

    if not redis_client.exists(user_key):
        redis_client.set(user_key, json.dumps({
            "created": str(datetime.now()),
            "sessions": []
        }))
        print(f"✅ New user created: {username}")

    session_id = f"{username}:{uuid.uuid4().hex[:8]}"

    user_data = json.loads(redis_client.get(user_key))
    user_data["sessions"].append(session_id)
    redis_client.set(user_key, json.dumps(user_data))

    return session_id, username


# ================================
# LOAD MODELS
# ================================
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

# Pre-create chain (performance)
prompt = ChatPromptTemplate.from_template("""
You are a market research expert analyzing market research reports.

Chat History:
{history}

Context (from market research documents):
{context}

Question:
{question}

Instructions:
- Look for CAGR values in the documents - they are explicitly marked as "CAGR (Compound Annual Growth Rate): X%"
- If you find CAGR, report it directly with the report name
- Reference the publication year and other metrics when relevant
- Answer clearly and directly
- If you cannot find the specific metric, say "Not available in data"
""")

chain = prompt | llm | StrOutputParser()


# ================================
# MYSQL CONNECTION
# ================================
conn = mysql.connector.connect(
    host=os.getenv("DB_HOST"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    database=os.getenv("DB_NAME")
)

cursor = conn.cursor(dictionary=True)


# ================================
# FILTER EXTRACTION (IMPROVED)
# ================================
def extract_filters(query):
    filters = {}
    q = query.lower()

    # Extract publish_year
    year_match = re.search(r"\b(20\d{2})\b", q)
    if year_match:
        filters["publish_year"] = int(year_match.group(1))

    # Extract report name (words after 'of' in queries like "CAGR of XYZ report")
    report_match = re.search(r"(?:of|for)\s+([^\?\n]+?)(?:\s+report|\?|$)", q, re.IGNORECASE)
    if report_match:
        report_name = report_match.group(1).strip()
        if report_name and len(report_name) > 2:  # Avoid single words
            filters["report_name"] = report_name

    return filters


# ================================
# MYSQL FILTER
# ================================
def get_filtered_report_ids(filters):
    if not filters:
        return None

    query = "SELECT id FROM reports WHERE 1=1"
    params = []

    if "report_name" in filters:
        query += " AND title LIKE %s"
        params.append(f"%{filters['report_name']}%")

    if "publish_year" in filters:
        query += " AND publish_year = %s"
        params.append(filters["publish_year"])

    if not params:
        return None

    try:
        cursor.execute(query, tuple(params))
        results = cursor.fetchall()
        ids = [str(r["id"]) for r in results] if results else None
        print(f"[DEBUG] DB Query: {query}")
        print(f"[DEBUG] Params: {params}")
        print(f"[DEBUG] Found {len(results) if results else 0} reports in DB")
        return ids
    except Exception as e:
        print(f"[ERROR] Database query failed: {e}")
        return None


# ================================
# HYBRID RETRIEVAL
# ================================
def hybrid_retrieval(query):
    filters = extract_filters(query)
    report_ids = get_filtered_report_ids(filters)

    print(f"[DEBUG] Extracted Filters: {filters}")
    print(f"[DEBUG] Filtered Report IDs: {report_ids}")

    # Get similar documents
    docs = vectorstore.similarity_search(query, k=10)
    print(f"[DEBUG] Initial retrieval: {len(docs)} documents")
    
    # Show first doc metadata for debugging
    if docs:
        print(f"[DEBUG] First doc metadata keys: {docs[0].metadata.keys()}")
        print(f"[DEBUG] First doc metadata: {docs[0].metadata}")

    # Filter by report_ids if available
    if report_ids:
        # Try matching by 'id' or 'report_id' fields
        filtered_docs = []
        for d in docs:
            doc_id = str(d.metadata.get("id") or d.metadata.get("report_id") or "")
            if doc_id in report_ids:
                filtered_docs.append(d)
        
        docs = filtered_docs
        print(f"[DEBUG] After ID filtering: {len(docs)} documents")

    # If no documents found after filtering, fall back to unfiltered search
    if not docs:
        print(f"[DEBUG] No documents matched filters, falling back to unfiltered search")
        docs = vectorstore.similarity_search(query, k=10)

    print(f"[DEBUG] Final retrieved docs: {len(docs)}")
    for i, doc in enumerate(docs[:3]):
        print(f"  Doc {i+1} title: {doc.metadata.get('title', 'N/A')}")

    return docs


# ================================
# RERANK
# ================================
def rerank_documents(query, docs, top_k=3):
    pairs = [(query, d.page_content[:300]) for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    return [d for d, _ in ranked[:top_k]]


# ================================
# FORMAT DOCS WITH METADATA
# ================================
def format_docs(docs):
    formatted = []
    for i, d in enumerate(docs, 1):
        title = d.metadata.get('title', 'Unknown Report')
        author = d.metadata.get('author', '')
        industry = d.metadata.get('industry', '')
        region = d.metadata.get('region', '')
        publish_year = d.metadata.get('publish_year', '')
        cagr = d.metadata.get('cagr', '')
        content = d.page_content[:400]
        
        # Start with report info
        doc_str = f"[Document {i}]\n"
        doc_str += f"Title: {title}\n"
        
        # Add key metrics on separate lines for clarity
        if cagr:
            doc_str += f"CAGR (Compound Annual Growth Rate): {cagr}%\n"
        if publish_year:
            doc_str += f"Publication Year: {publish_year}\n"
        if industry:
            doc_str += f"Industry: {industry}\n"
        if region:
            doc_str += f"Region: {region}\n"
        if author:
            doc_str += f"Author: {author}\n"
        
        # Add content
        doc_str += f"\nContent:\n{content}"
        formatted.append(doc_str)
    
    result = "\n\n---\n\n".join(formatted)
    print(f"[DEBUG] Formatted context with {len(docs)} documents")
    return result


# ================================
# EXTRACT KEY METRICS
# ================================
def extract_metrics(docs):
    """Extract key metrics from documents for better LLM understanding"""
    metrics = []
    for doc in docs:
        cagr = doc.metadata.get('cagr')
        title = doc.metadata.get('title', '')
        year = doc.metadata.get('publish_year', '')
        
        if cagr and title:
            metrics.append(f"CAGR of {title}: {cagr}%")
    
    return metrics

# ================================
# CONTEXT BUILDER
# ================================
def get_context(query):
    docs = hybrid_retrieval(query)
    docs = rerank_documents(query, docs)
    
    # Extract key metrics to guide LLM
    metrics = extract_metrics(docs)
    if metrics:
        metrics_str = "\n[KEY METRICS FOUND]\n" + "\n".join(metrics) + "\n\n"
        print(f"[DEBUG] Extracted metrics: {metrics}")
    else:
        metrics_str = ""
    
    formatted_context = format_docs(docs)
    return metrics_str + formatted_context


# ================================
# MAIN FUNCTION
# ================================
def ask_question(query, session_id):

    # 🔥 CACHE (per-user)
    cached = get_cache(query, session_id)
    if cached:
        print("⚡ Cache hit")
        return cached

    # 🔥 MEMORY
    history = get_chat_history(session_id)
    history_text = "\n".join(history[-6:])

    # 🔥 CONTEXT
    context = get_context(query)

    # 🔥 LLM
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


# ================================
# CHAT LOOP
# ================================
session_id, username = get_session()

print(f"\n👤 User: {username}")
print(f"📌 Session: {session_id}")

while True:
    query = input("\nAsk: ").strip()

    if query.lower() == "exit":
        print(f"👋 Goodbye {username}")
        break

    if not query:
        continue

    answer = ask_question(query, session_id)

    print("\nAnswer:", answer)