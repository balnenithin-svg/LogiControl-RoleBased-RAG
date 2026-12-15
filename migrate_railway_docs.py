import hashlib
import os

from dotenv import load_dotenv
from supabase import create_client
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.rag import RoleBasedRAG

load_dotenv(override=True)

# Keep this True for the first preview.
DRY_RUN = False

DOCS = [
    {
        "id": "LOG-TRACK-001",
        "file": "shipment_tracking.txt",
        "title": "Shipment Tracking",
        "category": "Shipment Tracking",
        "summary": "Shipment identification, tracking processes, shipment statuses, exceptions, and customer communication.",
        "tags": ["shipment", "tracking", "status", "exceptions"],
    },
    {
        "id": "LOG-DELAY-002",
        "file": "delivery_delay_sop.txt",
        "title": "Delivery Delay Standard Operating Procedure",
        "category": "Standard Operating Procedures",
        "summary": "Delay identification, investigation, corrective actions, escalation, customer updates, and resolution.",
        "tags": ["delivery", "delay", "SOP", "escalation"],
    },
    {
        "id": "LOG-DISPATCH-003",
        "file": "dispatch_escalation_policy.txt",
        "title": "Dispatch and Escalation Policy",
        "category": "Dispatch Management",
        "summary": "Dispatch responsibilities, dispatch processes, route coordination, exception handling, and escalation.",
        "tags": ["dispatch", "routes", "escalation", "operations"],
    },
    {
        "id": "LOG-CUSTOMER-004",
        "file": "customer_support_policy.txt",
        "title": "Customer Support Policy",
        "category": "Customer Support",
        "summary": "Customer identity verification, shipment enquiries, delay communication, complaints, and issue closure.",
        "tags": ["customer", "support", "complaints", "communication"],
    },
    {
        "id": "LOG-ADMIN-001",
        "file": "admin_role_policy.txt",
        "title": "Administrator Role Policy",
        "category": "Administration",
        "summary": "Administrator responsibilities covering user management, access control, monitoring, and security.",
        "tags": ["admin", "access control", "security", "user management"],
    },
]

def main():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY")

    if not url or not key:
        raise RuntimeError("Supabase environment variables are missing.")

    data_dir = os.path.join(os.path.dirname(__file__), "data")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
    )

    rag = RoleBasedRAG()
    supabase = create_client(url, key)

    document_rows = []
    chunk_rows = []
    all_chunk_texts = []

    for doc in DOCS:
        path = os.path.join(data_dir, doc["file"])

        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing source file: {path}")

        with open(path, "r", encoding="utf-8") as file:
            original_text = file.read()

        if not original_text.strip():
            raise ValueError(f"Source file is empty: {doc['file']}")

        pieces = splitter.split_text(original_text)

        document_rows.append({
            "id": doc["id"],
            "title": doc["title"],
            "category": doc["category"],
            "summary": doc["summary"],
            "tags": doc["tags"],
            "version": "1.0.0",
        })

        for index, piece in enumerate(pieces):
            chunk_id = hashlib.sha256(
                f"{doc['id']}:{index}:{piece}".encode("utf-8")
            ).hexdigest()

            chunk_rows.append({
                "id": chunk_id,
                "document_id": doc["id"],
                "section_heading": doc["title"],
                "chunk_index": index,
                "content": piece,
                "token_count": max(1, len(piece) // 4),
                "metadata": {
                    "source_file": doc["file"],
                    "migration_source": "Railway",
                },
            })

            all_chunk_texts.append(piece)

        print(f"Prepared: {doc['file']} — {len(pieces)} chunks")

    print("\nGenerating embeddings...")
    embeddings = rag.embeddings.embed_documents(all_chunk_texts)

    if len(embeddings) != len(chunk_rows):
        raise RuntimeError("Embedding count does not match chunk count.")

    for row, embedding in zip(chunk_rows, embeddings):
        if len(embedding) != 768:
            raise RuntimeError(
                f"Unexpected embedding dimensions: {len(embedding)}"
            )
        row["embedding"] = embedding

    print("\n--- MIGRATION PREVIEW ---")
    print("Documents:", len(document_rows))
    print("Chunks:", len(chunk_rows))
    print("Embeddings:", len(embeddings))
    print("Embedding dimensions:", len(embeddings[0]))

    for doc in DOCS:
        count = sum(
            1 for row in chunk_rows
            if row["document_id"] == doc["id"]
        )
        print(f"{doc['id']}: {count} chunks")

    if DRY_RUN:
        print("\nDRY RUN ONLY: No data was inserted into Supabase.")
        return

    existing = (
        supabase.table("knowledge_documents")
        .select("id")
        .in_("id", [doc["id"] for doc in DOCS])
        .execute()
    )

    if existing.data:
        existing_ids = [row["id"] for row in existing.data]
        raise RuntimeError(
            f"Migration stopped. These document IDs already exist: {existing_ids}"
        )

    print("\nInserting document records...")
    supabase.table("knowledge_documents").insert(document_rows).execute()

    print("Inserting knowledge chunks...")
    supabase.table("knowledge_chunks").insert(chunk_rows).execute()

    print("\nMigration completed successfully.")

if __name__ == "__main__":
    main()
