# ================================
# IMPORTS
# ================================
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_core.messages import HumanMessage, AIMessage

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from sentence_transformers import CrossEncoder


# ================================
# MEMORY (STORE CHAT HISTORY)
# ================================
chat_history = []


# ================================
# LOAD EMBEDDINGS + FAISS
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


# ================================
# RERANKER
# ================================
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-4-v2")


def rerank_documents(query, docs, top_k=5):
    if not docs:
        return []
    
    # Trim to first 800 chars for scoring (faster)
    pairs = [(query, doc.page_content[:800]) for doc in docs]
    scores = reranker.predict(pairs)

    scored_docs = list(zip(docs, scores))
    ranked_docs = sorted(scored_docs, key=lambda x: x[1], reverse=True)

    return [doc for doc, score in ranked_docs[:top_k]]


def retrieve_with_rerank(query):
    docs = vectorstore.similarity_search(query, k=20)  # Increased from 10
    if not docs:
        print(f"⚠️ No documents found for query: {query}")
        return []
    ranked = rerank_documents(query, docs, top_k=5)  # Increased from 3
    print(f"📌 Retrieved {len(ranked)} documents")
    return ranked


# ================================
# FORMAT DOCS
# ================================
def format_docs(docs):
    if not docs:
        return "[No relevant documents found in database]"
    
    formatted = []
    for doc in docs:
        title = doc.metadata.get('title', 'Unknown')
        page = doc.metadata.get('page', 'N/A')
        # Increased from 400 to 1500 characters to provide more context
        content = doc.page_content[:1500]  
        formatted.append(f"Source: {title} (Page {page})\n{content}")
    
    return "\n\n".join(formatted)


# ================================
# FORMAT CHAT HISTORY
# ================================
def format_chat_history():
    history_text = ""
    for msg in chat_history:
        if isinstance(msg, HumanMessage):
            history_text += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history_text += f"Assistant: {msg.content}\n"
    return history_text


# ================================
# LLM
# ================================
llm = ChatOllama(
    model="mistral",
    temperature=0
)


# ================================
# PROMPT (WITH MEMORY)
# ================================
prompt = ChatPromptTemplate.from_template("""
You are a detailed market research expert. Your task is to answer questions based ONLY on the provided context.

IMPORTANT RULES:
1. Extract your answer ONLY from the context provided below
2. DO NOT use general knowledge
3. If you find relevant data in the context, provide the specific numbers/information
4. Always cite which source document the information comes from
5. If the exact information is not in the context, say: "This specific information is not available in the provided documents"

Chat History (for context):
{history}

RELEVANT DOCUMENTS:
{context}

User Question:
{question}

DETAILED ANSWER:
""")


# ================================
# RAG CHAIN WITH MEMORY
# ================================
rag_chain = (
    {
        "context": lambda x: format_docs(retrieve_with_rerank(x)),
        "question": RunnablePassthrough(),
        "history": lambda x: format_chat_history()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# ================================
# CHAT LOOP
# ================================
print(f"✅ Vector store loaded successfully")
print(f"📊 Total documents in index: {vectorstore.index.ntotal}")
print("\n💡 Start asking questions (type 'exit' to quit)\n")

while True:
    query = input("\nAsk: ")

    if query.lower() == "exit":
        break

    # Validate retrieval
    retrieved_docs = retrieve_with_rerank(query)
    
    if not retrieved_docs:
        print("\n❌ Answer: No relevant documents found for this query. Try rephrasing.")
        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content="No relevant documents found."))
        continue

    # Get response
    response = rag_chain.invoke(query)

    print("\nAnswer:", response)

    # Save memory
    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=response))