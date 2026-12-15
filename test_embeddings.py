
from dotenv import load_dotenv
from app.rag import RoleBasedRAG

load_dotenv()

rag = RoleBasedRAG()

embedding = rag.embeddings.embed_query(
    "LogiControl shipment tracking test"
)

print("Embedding generated successfully!")
print("Embedding dimensions:", len(embedding))
