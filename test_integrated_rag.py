from dotenv import load_dotenv
from app.rag import RoleBasedRAG

load_dotenv(override=True)

rag = RoleBasedRAG()

result = rag.ask(
    question="What is the shipment tracking process?",
    role="admin",
)

print("\nINTEGRATION TEST RESULT")
print("=======================")
print("Role:", result["role"])
print("Sources:", result["sources"])
print("Answer:")
print(result["answer"])