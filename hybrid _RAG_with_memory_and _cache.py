import mysql.connector
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from sentence_transformers import CrossEncoder

chat_history = []
cache = {}   # simple cache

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

    # Only extract publish_year - category column doesn't exist in DB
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

    cursor.execute(query, tuple(params))
    results = cursor.fetchall()

    ids = [str(row["id"]) for row in results]

    return ids if ids else None

def hybrid_retrieval(query):
    filters = extract_filters(query)
    report_ids = get_filtered_report_ids(filters)

    docs = vectorstore.similarity_search(query, k=10)

    if report_ids:
        docs = [
            doc for doc in docs
            if str(doc.metadata.get("report_id")) in report_ids
        ]

    if not docs:
        docs = vectorstore.similarity_search(query, k=10)

    return docs

def rerank_documents(query, docs, top_k=3):
    pairs = [(query, doc.page_content[:500]) for doc in docs]

    scores = reranker.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in ranked[:top_k]]

def format_docs(docs):
    formatted = []
    for doc in docs:
        title = doc.metadata.get('title', 'Unknown Report')
        author = doc.metadata.get('author', '')
        industry = doc.metadata.get('industry', '')
        region = doc.metadata.get('region', '')
        publish_year = doc.metadata.get('publish_year', '')
        cagr = doc.metadata.get('cagr', '')
        content = doc.page_content[:400]
        
        # Build formatted string with metadata
        meta_str = f"Title: {title}\n"
        if author:
            meta_str += f"Author: {author}\n"
        if industry:
            meta_str += f"Industry: {industry}\n"
        if region:
            meta_str += f"Region: {region}\n"
        if publish_year:
            meta_str += f"Publication Year: {publish_year}\n"
        if cagr:
            meta_str += f"CAGR: {cagr}%\n"
        
        meta_str += f"\nContent:\n{content}"
        formatted.append(meta_str)
    
    return "\n\n".join(formatted)
    
def format_chat_history():
    history = ""
    for msg in chat_history[-6:]:
        if isinstance(msg, HumanMessage):
            history += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history += f"Assistant: {msg.content}\n"
    return history

def get_context(query):
    docs = hybrid_retrieval(query)
    docs = rerank_documents(query, docs)
    return format_docs(docs)

prompt = ChatPromptTemplate.from_template("""
You are a market research expert. Use the metadata and content provided to answer questions accurately.

IMPORTANT: Pay close attention to metadata fields like CAGR, industry, region, publication year, and author when available.

Chat History:
{history}

Context (includes metadata and content):
{context}

Question:
{question}

Instructions:
1. If CAGR or other specific metrics are in the metadata/context, state them clearly
2. Reference the report title and year when relevant
3. Answer clearly and concisely
4. Only say "Not available in data" if the specific information is truly not in the context
""")

rag_chain = (
    {
        "context": lambda x: get_context(x),
        "question": RunnablePassthrough(),
        "history": lambda x: format_chat_history()
    }
    | prompt
    | llm
    | StrOutputParser()
)

def ask_question(query):
    q = query.lower().strip()

    # ⚡ CACHE CHECK
    if q in cache:
        print("\n⚡ Cache hit")
        return cache[q]

    # Run full pipeline
    response = rag_chain.invoke(query)

    # Store in cache
    cache[q] = response

    return response

while True:
    query = input("\nAsk: ")

    if query.lower() == "exit":
        break

    response = ask_question(query)

    print("\nAnswer:", response)

    # Save memory
    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=response))