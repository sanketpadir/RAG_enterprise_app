# ================================
# IMPORTS
# ================================
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List
from datetime import datetime
from dotenv import load_dotenv

import redis, json, os, re
import mysql.connector

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

load_dotenv()

# ================================
# INIT
# ================================
app = FastAPI()

redis_client = redis.Redis(host="localhost", port=6379, decode_responses=True)

CACHE_TTL = 3600
MEMORY_TTL = 86400
MAX_HISTORY = 10

# ================================
# REQUEST MODEL
# ================================
class QueryRequest(BaseModel):
    query: str
    session_id: str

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

llm = ChatOllama(model="mistral", temperature=0)

# ================================
# PROMPT
# ================================
prompt = ChatPromptTemplate.from_template("""
You are a market research expert. Your job is to answer questions ONLY using the provided documents.

IMPORTANT RULES:
1. Search through ALL provided documents [DOC 1], [DOC 2], etc.
2. Extract specific numbers, percentages, and metrics like CAGR, growth rates, market sizes
3. If the answer contains CAGR, always mention the exact percentage and time period
4. ONLY use information from the provided documents
5. If you cannot find the exact information after checking all documents, say "Not available in the provided documents"

Chat History:
{history}

DOCUMENTS:
{context}

Question:
{question}

Detailed Answer:
""")

# ================================
# MYSQL
# ================================
try:
    print(f"🔌 Connecting to MySQL...")
    print(f"   Host: {os.getenv('DB_HOST')}")
    print(f"   User: {os.getenv('DB_USER')}")
    print(f"   Database: {os.getenv('DB_NAME')}")
    
    conn = mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME"),
        use_pure=True,
        auth_plugin='mysql_native_password'
    )
    cursor = conn.cursor(dictionary=True)
    print("✅ MySQL connected successfully\n")
except mysql.connector.Error as e:
    print(f"❌ MySQL Connection Error: {e}")
    print(f"   Make sure MySQL80 is running: Start-Service MySQL80")
    exit(1)

# ================================
# CACHE
# ================================
def normalize_query(q):
    return q.lower().strip()

def get_cache(q):
    return redis_client.get(f"cache:{normalize_query(q)}")

def set_cache(q, res):
    redis_client.setex(f"cache:{normalize_query(q)}", CACHE_TTL, res)

# ================================
# MEMORY
# ================================
def get_history(session_id):
    h = redis_client.get(f"history:{session_id}")
    return json.loads(h) if h else []

def save_history(session_id, history):
    redis_client.setex(
        f"history:{session_id}",
        MEMORY_TTL,
        json.dumps(history[-MAX_HISTORY:])
    )

# ================================
# HYBRID SEARCH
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


def get_ids(filters):
    if not filters:
        return None

    query = "SELECT id FROM reports WHERE 1=1"
    params = []

    # Filter by report name (title) - this is crucial for getting the right report's CAGR
    if "report_name" in filters:
        query += " AND title LIKE %s"
        params.append(f"%{filters['report_name']}%")

    # Filter by publish year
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


def hybrid_search(query):
    filters = extract_filters(query)
    ids = get_ids(filters)

    print(f"[DEBUG] Extracted Filters: {filters}")
    print(f"[DEBUG] Filtered Report IDs: {ids}")

    docs = vectorstore.similarity_search(query, k=30)  # Increased from 10 to 30
    print(f"[DEBUG] Initial retrieval: {len(docs)} documents")

    if ids:
        # Try matching by 'id' or 'report_id' fields
        filtered_docs = []
        for d in docs:
            doc_id = str(d.metadata.get("id") or d.metadata.get("report_id") or "")
            if doc_id in ids:
                filtered_docs.append(d)
        
        docs = filtered_docs
        print(f"[DEBUG] After ID filtering: {len(docs)} documents")

    if not docs:
        print(f"[DEBUG] No documents matched filters, falling back to unfiltered search")
        docs = vectorstore.similarity_search(query, k=30)  # Increased from 10 to 30

    return docs


def rerank(query, docs):
    pairs = [(query, d.page_content[:1500]) for d in docs]  # Increased from 300 to 1500
    scores = reranker.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [d for d, _ in ranked[:8]]  # Increased from 3 to 8


def format_docs(docs):
    if not docs:
        return "[No documents found]"
    
    formatted = []
    for i, doc in enumerate(docs, 1):
        title = doc.metadata.get('title', 'Unknown')
        author = doc.metadata.get('author', '')
        industry = doc.metadata.get('industry', '')
        region = doc.metadata.get('region', '')
        publish_year = doc.metadata.get('publish_year', '')
        cagr = doc.metadata.get('cagr', '')
        page = doc.metadata.get('page', 'N/A')
        content = doc.page_content[:2000]
        
        # Build formatted string with metadata
        doc_str = f"[DOC {i}] {title}\n"
        if author:
            doc_str += f"Author: {author} | "
        if industry:
            doc_str += f"Industry: {industry} | "
        if region:
            doc_str += f"Region: {region} | "
        if publish_year:
            doc_str += f"Year: {publish_year} | "
        if cagr:
            doc_str += f"CAGR (Compound Annual Growth Rate): {cagr}% | "
        if page != 'N/A':
            doc_str += f"Page: {page}"
        
        doc_str += f"\n\nContent:\n{content}"
        formatted.append(doc_str)
    
    return "\n\n".join(formatted)


# ================================
# EXTRACT KEY METRICS
# ================================
def extract_metrics(docs):
    """Extract key metrics from documents for better LLM understanding"""
    metrics = []
    for doc in docs:
        cagr = doc.metadata.get('cagr')
        title = doc.metadata.get('title', '')
        
        if cagr and title:
            metrics.append(f"CAGR of {title}: {cagr}%")
    
    return metrics

# ================================
# API ENDPOINT - /chat (for frontend)
# ================================
@app.post("/chat")
def chat(req: QueryRequest):
    try:
        # CACHE
        cached = get_cache(req.query)
        if cached:
            return {"answer": cached}

        # MEMORY
        history = get_history(req.session_id)
        history_text = "\n".join(history[-6:])

        # RETRIEVAL
        docs = hybrid_search(req.query)
        docs = rerank(req.query, docs)
        
        # Extract key metrics to guide LLM
        metrics = extract_metrics(docs)
        if metrics:
            metrics_str = "[KEY METRICS FOUND]\n" + "\n".join(metrics) + "\n\n"
        else:
            metrics_str = ""
        
        formatted_context = format_docs(docs)
        context = metrics_str + formatted_context

        # LLM
        chain = prompt | llm | StrOutputParser()
        
        response = chain.invoke({
            "history": history_text,
            "context": context,
            "question": req.query
        })

        # SAVE CACHE
        set_cache(req.query, response)

        # SAVE MEMORY
        history.append(f"User: {req.query}")
        history.append(f"Assistant: {response}")
        save_history(req.session_id, history)

        return {"answer": response}
        
    except Exception as e:
        return {"error": str(e), "answer": f"Error: {str(e)}"}


# ================================
# STREAMING API - /chat-stream (optional)
# ================================
@app.post("/chat-stream")
def chat_stream(req: QueryRequest):

    def generate():

        # CACHE
        cached = get_cache(req.query)
        if cached:
            yield cached
            return

        # MEMORY
        history = get_history(req.session_id)
        history_text = "\n".join(history[-6:])

        # RETRIEVAL
        docs = hybrid_search(req.query)
        docs = rerank(req.query, docs)
        context = format_docs(docs)

        # FORMAT PROMPT
        formatted_prompt = prompt.format(
            history=history_text,
            context=context,
            question=req.query
        )

        # STREAM LLM
        stream = llm.stream(formatted_prompt)

        full_response = ""

        for chunk in stream:
            token = chunk.content
            full_response += token
            yield token

        # SAVE CACHE
        set_cache(req.query, full_response)

        # SAVE MEMORY
        history.append(f"User: {req.query}")
        history.append(f"Assistant: {full_response}")
        save_history(req.session_id, history)

    return StreamingResponse(generate(), media_type="text/plain")


# ================================
# RUN SERVER
# ================================
if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("🚀 Starting RAG Backend Server")
    print("="*60)
    print("📍 API: http://127.0.0.1:8000")
    print("📚 Docs: http://127.0.0.1:8000/docs")
    print("💬 Frontend should call: POST http://127.0.0.1:8000/chat")
    print("="*60 + "\n")
    
    uvicorn.run(app, host="127.0.0.1", port=8000)