import re
from typing import Any, TypedDict

from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END


_STATUS_PATTERNS = [
    (re.compile(r"\bin[\s_-]+transit\b", re.IGNORECASE), "In Transit"),
    (re.compile(r"\bshipped\b", re.IGNORECASE), "Shipped"),
    (re.compile(r"\bdelayed\b", re.IGNORECASE), "Delayed"),
    (re.compile(r"\bdelivered\b", re.IGNORECASE), "Delivered"),
]

_SHIPMENT_NOUN_PATTERN = re.compile(
    r"\b(shipments?|orders?|deliveries)\b",
    re.IGNORECASE,
)

_LISTING_CUE_PATTERN = re.compile(
    r"\b(show|list|find|get|fetch|display|give|which|what\s+are|currently)\b",
    re.IGNORECASE,
)

_POLICY_EXCLUSION_PATTERN = re.compile(
    r"\b(policy|policies|sop|procedure|procedures|guideline|guidelines|handled|rule|rules)\b",
    re.IGNORECASE,
)

_LIMIT_PATTERN = re.compile(
    r"\b(\d{1,2})\s+(?:(?:in[\s_-]+transit|shipped|delayed|delivered|current|currently|active)\s+)*(?:shipments?|orders?|deliveries)\b",
    re.IGNORECASE,
)


def extract_shipment_listing_params(question: str) -> dict[str, Any] | None:
    """
    Detect whether a natural-language question is requesting a shipment list
    filtered by delivery status, and return {"status": ..., "limit": ...}.
    """
    text = (question or "").strip()
    if not text:
        return None

    if _POLICY_EXCLUSION_PATTERN.search(text):
        return None

    if not _SHIPMENT_NOUN_PATTERN.search(text):
        return None

    if not _LISTING_CUE_PATTERN.search(text):
        return None

    matched_status = None
    for pattern, canonical_label in _STATUS_PATTERNS:
        if pattern.search(text):
            matched_status = canonical_label
            break

    if not matched_status:
        return None

    limit = 5
    limit_match = _LIMIT_PATTERN.search(text)
    if limit_match:
        parsed_limit = int(limit_match.group(1))
        if parsed_limit >= 1:
            limit = min(parsed_limit, 50)

    return {
        "status": matched_status,
        "limit": limit,
    }


def create_shipment_listing_tool(supabase_rag: Any, role: str):
    """
    Create a role-bound LangChain tool for listing shipments by delivery status.
    """

    @tool
    def list_shipments_by_status(status: str, limit: int = 5) -> list[dict]:
        """
        Retrieve shipments from Supabase filtered by delivery status
        (In Transit, Shipped, Delayed, or Delivered), returning Order ID,
        delivery status, assigned operator, and priority when available.
        """
        return supabase_rag.list_shipments_by_status(
            status=status,
            limit=limit,
            role=role,
        )

    return list_shipments_by_status


class ShipmentChatState(TypedDict, total=False):
    question: str
    role: str
    status: str
    limit: int
    shipments: list[dict[str, Any]]
    answer: str
    error: str


def create_shipment_listing_graph(supabase_rag: Any):
    """
    Build a LangGraph workflow that parses a shipment-listing request,
    invokes the role-bound list_shipments_by_status tool, and formats
    the verified Supabase records without fabricating any data.
    """

    def parse_query(state: ShipmentChatState) -> dict[str, Any]:
        params = extract_shipment_listing_params(state.get("question", ""))
        if not params:
            return {
                "error": "Could not determine delivery status for shipment listing."
            }
        return {
            "status": params["status"],
            "limit": params["limit"],
        }

    def run_listing_tool(state: ShipmentChatState) -> dict[str, Any]:
        if state.get("error"):
            return {}

        listing_tool = create_shipment_listing_tool(
            supabase_rag=supabase_rag,
            role=state.get("role", ""),
        )
        shipments = listing_tool.invoke({
            "status": state["status"],
            "limit": state.get("limit", 5),
        })
        return {"shipments": shipments}

    def format_response(state: ShipmentChatState) -> dict[str, Any]:
        if state.get("error"):
            return {"answer": state["error"]}

        shipments = state.get("shipments") or []
        status = state.get("status", "requested")

        if not shipments:
            return {
                "answer": (
                    f"No shipments with status '{status}' were found "
                    "in the shipment database."
                )
            }

        lines = [
            f"Found {len(shipments)} shipment(s) with status {status}:",
            "",
        ]
        for idx, item in enumerate(shipments, start=1):
            order_id = item.get("order_id") or "Not available"
            delivery_status = item.get("delivery_status") or "Not available"
            operator = item.get("operator") or "Not available"
            priority = item.get("priority") or "Not available"
            lines.append(
                f"{idx}. Order ID: {order_id} | "
                f"Status: {delivery_status} | "
                f"Operator: {operator} | "
                f"Priority: {priority}"
            )

        return {"answer": "\n".join(lines)}

    builder = StateGraph(ShipmentChatState)
    builder.add_node("parse_query", parse_query)
    builder.add_node("run_listing_tool", run_listing_tool)
    builder.add_node("format_response", format_response)

    builder.add_edge(START, "parse_query")
    builder.add_edge("parse_query", "run_listing_tool")
    builder.add_edge("run_listing_tool", "format_response")
    builder.add_edge("format_response", END)

    return builder.compile()
