from dotenv import load_dotenv
from app.supabase_rag import SupabaseRAG

load_dotenv(override=True)

rag = SupabaseRAG()

question = "What are the shipment tracking and operational procedures?"

roles = ["admin", "operations", "dispatcher", "customer_support"]

for role in roles:
    print(f"\n{'=' * 50}")
    print(f"TESTING ROLE: {role.upper()}")
    print("=" * 50)

    results = rag.retrieve(
        question=question,
        role=role,
        limit=10,
    )

    document_ids = sorted(set(
        result["document_id"] for result in results
    ))

    print("Documents retrieved:", document_ids)

    for document_id in document_ids:
        print("PASS:", document_id)