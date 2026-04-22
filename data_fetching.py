import os
import boto3
import fitz
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
s3 = boto3.client("s3", region_name=region)

def load_pdfs_from_s3(bucket_name):
    documents = []
    
    try:
        response = s3.list_objects_v2(Bucket=bucket_name)
        
        if "Contents" not in response:
            print(f"⚠️ No objects found in bucket: {bucket_name}")
            return documents

        pdf_files = [obj for obj in response.get("Contents", []) if obj["Key"].endswith(".pdf")]
        print(f"📌 Found {len(pdf_files)} PDF files in S3")

        for obj in pdf_files:
            key = obj["Key"]
            print(f"📄 Loading: {key}")

            try:
                file_obj = s3.get_object(Bucket=bucket_name, Key=key)
                pdf_bytes = file_obj["Body"].read()

                doc = fitz.open(stream=pdf_bytes, filetype="pdf")

                text = ""
                for page in doc:
                    text += page.get_text()

                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={"source": key}
                        )
                    )
                    print(f"✅ Loaded: {key} ({len(text)} characters)")
                else:
                    print(f"⚠️ Empty PDF: {key}")
                    
            except Exception as e:
                print(f"❌ Error loading {key}: {e}")
                continue

    except Exception as e:
        print(f"❌ Error connecting to S3 or listing objects: {e}")
        print("💡 Ensure AWS credentials are configured and bucket name is correct")

    return documents

if __name__ == "__main__":
    try:
        result = load_pdfs_from_s3("rag-reports-bucket")
        print(f"\n✅ Total documents loaded: {len(result)}")
        if result:
            print(f"\nFirst document:")
            print(f"Content length: {len(result[0].page_content)} characters")
            print(f"Metadata: {result[0].metadata}")
    except Exception as e:
        print(f"❌ Error: {e}")
