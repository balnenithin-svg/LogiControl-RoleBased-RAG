
import os

from dotenv import load_dotenv
from supabase import create_client
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# Server-side document permissions
ROLE_DOCUMENT_IDS = {
    "admin": [
        "LOG-TRACK-001",
        "LOG-DELAY-002",
        "LOG-DISPATCH-003",
        "LOG-CUSTOMER-004",
        "LOG-ADMIN-001",
    ],
    "operations": [
        "LOG-TRACK-001",
        "LOG-DELAY-002",
        "LOG-DISPATCH-003",
    ],
    "dispatcher": [
        "LOG-TRACK-001",
        "LOG-DISPATCH-003",
    ],
    "customer_support": [
        "LOG-TRACK-001",
        "LOG-CUSTOMER-004",
    ],
}


class SupabaseRAG:

    def __init__(self):
        supabase_url = os.getenv("SUPABASE_URL")
        supabase_key = os.getenv("SUPABASE_SECRET_KEY")
        gemini_key = os.getenv("GEMINI_API_KEY")

        if not supabase_url or not supabase_key:
            raise RuntimeError(
                "SUPABASE_URL or SUPABASE_SECRET_KEY is missing"
            )

        if not gemini_key:
            raise RuntimeError("GEMINI_API_KEY is missing")

        self.supabase = create_client(
            supabase_url,
            supabase_key,
        )

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2",
            google_api_key=gemini_key,
            output_dimensionality=768,
        )

        print("Supabase RAG initialized successfully")

    def retrieve(self, question: str, role: str, limit: int = 5):

        role = role.lower().strip()

        if role not in ROLE_DOCUMENT_IDS:
            raise ValueError("Invalid user role")

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        allowed_document_ids = ROLE_DOCUMENT_IDS[role]

        print(f"Supabase RAG: Searching for role {role}")

        # Generate query embedding
        query_embedding = self.embeddings.embed_query(
            question.strip()
        )

        if len(query_embedding) != 768:
            raise RuntimeError(
                "Query embedding must contain 768 dimensions"
            )

        # Call role-aware Supabase hybrid search
        response = self.supabase.rpc(
            "hybrid_search_knowledge_chunks_for_role",
            {
                "query_text": question.strip(),
                "query_embedding": query_embedding,
                "allowed_document_ids": allowed_document_ids,
                "match_count": limit,
            },
        ).execute()

        results = response.data or []

        # Additional application-side permission validation
        permitted_results = [
            item for item in results
            if item.get("document_id") in allowed_document_ids
        ]

        print(
            f"Supabase RAG: Retrieved {len(permitted_results)} "
            f"authorized chunks"
        )

        return permitted_results

    def get_shipment(self, order_id: str):
        """
        Retrieve shipment details and GPS history for one order.
        """
        order_id = order_id.strip()

        if not order_id:
            raise ValueError("Order ID cannot be empty")

        # Retrieve the matching shipment
        order_response = (
            self.supabase
            .table("orders_logistics")
            .select("*")
            .eq("OrderID", order_id)
            .limit(1)
            .execute()
        )

        orders = order_response.data or []

        if not orders:
            return None

        shipment = orders[0]

        # Retrieve GPS monitoring records for this order
        monitor_response = (
            self.supabase
            .table("monitors_logistics")
            .select("orderId,operator,locations,createdAt,updatedAt")
            .eq("orderId", order_id)
            .execute()
        )

        monitoring_records = monitor_response.data or []

        return {
            "shipment": shipment,
            "monitoring": monitoring_records
        }

    @staticmethod
    def _normalize_listing_status(status: str) -> str:
        normalized = " ".join(str(status or "").strip().lower().replace("_", " ").split())
        aliases = {
            "in transit": "in_transit",
            "intransit": "in_transit",
            "shipped": "shipped",
            "delayed": "delayed",
            "delay": "delayed",
            "delivered": "delivered",
        }
        if normalized not in aliases:
            raise ValueError(
                "Unsupported delivery status. Supported statuses are: "
                "In Transit, Shipped, Delayed, and Delivered."
            )
        return aliases[normalized]

    @staticmethod
    def _derive_delivery_status(row: dict) -> str:
        is_delivered = (
            row.get("isDelivered") is True
            or row.get("Delivered_at") is not None
        )
        if is_delivered:
            return "Delivered"

        failure_reason = str(row.get("failureReason") or "").strip()
        if failure_reason and failure_reason.casefold() != "not recorded":
            return "Delayed"

        allocated_bike = row.get("AllocatedBikeID")
        if allocated_bike is not None and str(allocated_bike).strip() != "":
            return "In Transit"

        return "Not marked as delivered"

    def list_shipments_by_status(
        self,
        status: str,
        limit: int = 5,
        role: str | None = None,
    ) -> list[dict]:
        """
        Retrieve shipments filtered by delivery status with assigned operator.
        """
        if role is not None:
            normalized_role = str(role).lower().strip()
            if normalized_role not in ROLE_DOCUMENT_IDS:
                raise ValueError("Invalid user role")

        canonical_status = self._normalize_listing_status(status)

        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Result limit must be a positive integer.")

        bounded_limit = min(limit, 50)

        query = (
            self.supabase
            .table("orders_logistics")
            .select(
                "OrderID,isDelivered,Delivered_at,failureReason,"
                "AllocatedBikeID,Priority,updatedAt"
            )
        )

        if canonical_status == "delivered":
            query = query.eq("isDelivered", True).limit(bounded_limit)
        else:
            query = query.eq("isDelivered", False)

        order_response = query.execute()
        rows = order_response.data or []

        matched_rows = []
        for row in rows:
            derived = self._derive_delivery_status(row)

            if canonical_status == "delivered" and derived == "Delivered":
                matched_rows.append((row, derived))
            elif canonical_status == "delayed" and derived == "Delayed":
                matched_rows.append((row, derived))
            elif canonical_status == "in_transit" and derived == "In Transit":
                matched_rows.append((row, derived))
            elif canonical_status == "shipped":
                allocated = row.get("AllocatedBikeID")
                has_carrier = (
                    allocated is not None and str(allocated).strip() != ""
                )
                if derived != "Delivered" and derived != "Delayed" and has_carrier:
                    matched_rows.append((row, "Shipped"))

            if len(matched_rows) >= bounded_limit:
                break

        if not matched_rows:
            return []

        order_ids = [
            row.get("OrderID")
            for row, _ in matched_rows
            if row.get("OrderID")
        ]

        operators_by_order: dict[str, str] = {}
        if order_ids:
            monitor_response = (
                self.supabase
                .table("monitors_logistics")
                .select("orderId,operator")
                .in_("orderId", order_ids)
                .execute()
            )
            for record in (monitor_response.data or []):
                oid = record.get("orderId")
                op = str(record.get("operator") or "").strip()
                if oid and op and oid not in operators_by_order:
                    operators_by_order[oid] = op

        results = []
        for row, display_status in matched_rows:
            oid = row.get("OrderID")
            priority = row.get("Priority")
            results.append({
                "order_id": oid,
                "delivery_status": display_status,
                "operator": operators_by_order.get(oid),
                "priority": str(priority) if priority is not None else None,
            })

        return results