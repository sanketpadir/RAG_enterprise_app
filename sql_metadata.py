import mysql.connector
from data_fetching import load_pdfs_from_s3


# ---------------------------
# STEP 1: LOAD DOCUMENTS FROM S3
# ---------------------------
documents = load_pdfs_from_s3("rag-reports-bucket")

if not documents:
    raise ValueError("❌ No documents loaded from S3! Check AWS credentials and bucket name.")

print(f"\n✅ Loaded {len(documents)} documents from S3\n")


# ---------------------------
# STEP 2: CONNECT TO MYSQL
# ---------------------------
try:
    conn = mysql.connector.connect(
        host="127.0.0.1",
        user="sanket",
        password="Sanketp@123",
        database="RAG_data"
    )
    print("✅ Connected to MySQL")
except mysql.connector.Error as e:
    print(f"❌ Database connection error: {e}")
    print("⚠️ Continuing without metadata enrichment...")
    enriched_docs = documents
    raise

cursor = conn.cursor(dictionary=True)


# ---------------------------
# STEP 3: LOAD ALL METADATA (OPTIMIZED)
# ---------------------------
cursor.execute("SELECT * FROM reports")
all_meta = cursor.fetchall()

print(f"✅ Loaded {len(all_meta)} metadata records from database")

# Convert to dictionary using title as key
meta_dict = {row["title"]: row for row in all_meta}


# ---------------------------
# STEP 4: ENRICH DOCUMENTS
# ---------------------------
def enrich_metadata(documents):
    enriched_docs = []
    matched = 0
    unmatched = 0

    for doc in documents:
        file_name = doc.metadata["source"]

        # Extract title from filename
        title = file_name.replace(".pdf", "").strip()

        # Fetch metadata from dictionary
        meta = meta_dict.get(title)

        if meta:
            doc.metadata.update(meta)
            matched += 1
        else:
            unmatched += 1
            print(f"⚠️ No metadata found for: {title}")

        enriched_docs.append(doc)

    print(f"\n✅ Metadata matching: {matched} matched, {unmatched} unmatched")
    return enriched_docs


# ---------------------------
# STEP 5: RUN ENRICHMENT
# ---------------------------
enriched_docs = enrich_metadata(documents)


# ---------------------------
# STEP 6: VERIFY OUTPUT
# ---------------------------
print(f"\n✅ Total enriched documents: {len(enriched_docs)}\n")

for i in range(min(3, len(enriched_docs))):
    print(f"Document {i+1} metadata:")
    print(enriched_docs[i].metadata)
    print("-" * 50)


# ---------------------------
# STEP 7: CLOSE CONNECTION
# ---------------------------
cursor.close()
conn.close()
print("\n✅ Database connection closed")