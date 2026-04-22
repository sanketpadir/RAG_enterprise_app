from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from text_splitting import split_docs

print(f"📄 Total chunks to embed: {len(split_docs)}")

if len(split_docs) == 0:
    raise ValueError("❌ No documents found! Check data_fetching.py and sql_metadata.py")

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en"
)

vectorstore = FAISS.from_documents(
    split_docs,
    embedding_model
)

print(f"✅ Vector store created with {vectorstore.index.ntotal} documents")

# Save index locally
vectorstore.save_local("faiss_index")

vectorstore = FAISS.load_local("faiss_index", embedding_model, allow_dangerous_deserialization=True)

print(f"✅ Vector store loaded with {vectorstore.index.ntotal} documents")

query = "automotive mirror market growth"

results = vectorstore.similarity_search(query, k=3)

print(f"\n📌 Test query results for: '{query}'")
for i, doc in enumerate(results):
    print(f"\nResult {i+1}:")
    print(f"Source: {doc.metadata.get('title', 'Unknown')}")
    print(f"Content: {doc.page_content[:200]}...")
    print(doc.metadata)