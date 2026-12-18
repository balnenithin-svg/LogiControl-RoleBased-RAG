
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt


class ReassignmentState(TypedDict, total=False):
    order_id: str
    new_operator: str
    user_id: str
    role: str
    shipment: dict[str, Any]
    monitoring: list[dict[str, Any]]
    monitor_id: str
    old_operator: str
    approved: bool
    error: str
    result: dict[str, Any]
    steps: list[dict[str, str]]


def create_agent_graph(supabase):

    def add_step(state, name, detail):
        return {
            "steps": state.get("steps", [])
            + [{"step": name, "detail": detail}]
        }

    # Node 1: Load shipment and monitoring information
    def load_shipment(state):
        order_id = str(state.get("order_id") or "").strip()

        if not order_id:
            return {
                "error": "Order ID is required.",
                **add_step(state, "load_shipment", "Missing order ID.")
            }

        try:
            response = (
                supabase.table("orders_logistics")
                .select("*")
                .eq("OrderID", order_id)
                .limit(1)
                .execute()
            )

            orders = response.data or []

            if len(orders) != 1:
                return {
                    "error": f"Shipment {order_id} was not found.",
                    **add_step(state, "load_shipment", "Shipment not found.")
                }

            monitor_response = (
                supabase.table("monitors_logistics")
                .select(
                    "_id,orderId,operator,locations,createdAt,updatedAt"
                )
                .eq("orderId", order_id)
                .execute()
            )

            monitoring = monitor_response.data or []

            return {
                "shipment": orders[0],
                "monitoring": monitoring,
                **add_step(
                    state,
                    "load_shipment",
                    f"Loaded shipment {order_id}."
                )
            }

        except Exception:
            return {
                "error": "Unable to retrieve shipment information.",
                **add_step(
                    state,
                    "load_shipment",
                    "Database retrieval failed."
                )
            }

    # Node 2: Validate shipment status
    def validate_shipment(state):
        shipment = state.get("shipment", {})

        if not shipment:
            return {
                "error": state.get("error", "Shipment unavailable.")
            }

        status = str(
            shipment.get("status") or ""
        ).strip().lower()

        delivery_status = str(
            shipment.get("Delivery Status") or ""
        ).strip().lower()

        failure_reason = str(
            shipment.get("failureReason") or ""
        ).strip().lower()

        cancelled = (
            shipment.get("isCancelled") is True
            or status in ("cancelled", "canceled")
            or "cancel" in failure_reason
            or delivery_status in (
                "cancelled",
                "canceled",
                "shipping canceled"
            )
        )

        delivered = (
            shipment.get("isDelivered") is True
            or shipment.get("Delivered_at") is not None
            or status == "delivered"
            or delivery_status == "delivered"
        )

        if cancelled:
            return {
                "error": "Cancelled shipments cannot be reassigned.",
                **add_step(
                    state,
                    "validate_shipment",
                    "Shipment is cancelled."
                )
            }

        if delivered:
            return {
                "error": "Delivered shipments cannot be reassigned.",
                **add_step(
                    state,
                    "validate_shipment",
                    "Shipment is already delivered."
                )
            }

        delayed = (
            status == "delayed"
            or (
                bool(failure_reason)
                and failure_reason != "not recorded"
            )
        )

        if not delayed:
            return {
                "error": "Shipment is not marked as delayed.",
                **add_step(
                    state,
                    "validate_shipment",
                    "Shipment is not delayed."
                )
            }

        return add_step(
            state,
            "validate_shipment",
            "Shipment passed validation."
        )

    # Node 3: Prepare reassignment proposal
    def prepare_reassignment(state):
        monitoring = state.get("monitoring", [])

        new_operator = str(
            state.get("new_operator") or ""
        ).strip()

        if not new_operator:
            return {
                "error": "New operator name is required.",
                **add_step(
                    state,
                    "prepare_reassignment",
                    "New operator is missing."
                )
            }

        if len(monitoring) != 1:
            return {
                "error": (
                    "Expected exactly one monitoring record. "
                    "Manual review is required."
                ),
                **add_step(
                    state,
                    "prepare_reassignment",
                    "Monitoring record is missing or ambiguous."
                )
            }

        record = monitoring[0]

        old_operator = str(
            record.get("operator") or ""
        ).strip()

        if not old_operator:
            return {
                "error": "Current operator is missing.",
                **add_step(
                    state,
                    "prepare_reassignment",
                    "Current operator is missing."
                )
            }

        if old_operator.casefold() == new_operator.casefold():
            return {
                "error": "New operator must differ from current operator.",
                **add_step(
                    state,
                    "prepare_reassignment",
                    "No reassignment is required."
                )
            }

        if not record.get("_id"):
            return {
                "error": "Monitoring record has no valid ID.",
                **add_step(
                    state,
                    "prepare_reassignment",
                    "Monitoring record ID is missing."
                )
            }

        return {
            "monitor_id": str(record["_id"]),
            "old_operator": old_operator,
            "new_operator": new_operator,
            **add_step(
                state,
                "prepare_reassignment",
                f"Prepared reassignment from {old_operator} to {new_operator}."
            )
        }

    # Node 4: Request explicit human approval
    def approval_gate(state):
        decision = interrupt({
            "type": "dispatcher_reassignment",
            "order_id": state["order_id"],
            "current_operator": state["old_operator"],
            "proposed_operator": state["new_operator"],
            "message": "Approve this dispatcher reassignment?"
        })

        approved = (
            isinstance(decision, dict)
            and decision.get("approved") is True
        )

        return {
            "approved": approved,
            **add_step(
                state,
                "human_approval",
                (
                    "Reassignment approved."
                    if approved
                    else "Reassignment rejected."
                )
            )
        }

    # Node 5: Update database only after approval
    def apply_reassignment(state):
        if state.get("approved") is not True:
            return {
                "error": "Reassignment was not approved.",
                **add_step(
                    state,
                    "apply_reassignment",
                    "No database update performed."
                )
            }

        try:
            updated = (
                supabase.table("monitors_logistics")
                .update({
                    "operator": state["new_operator"],
                    "updatedAt": datetime.now(
                        timezone.utc
                    ).isoformat()
                })
                .eq("_id", state["monitor_id"])
                .eq("orderId", state["order_id"])
                .eq("operator", state["old_operator"])
                .select("_id,orderId,operator,updatedAt")
                .execute()
            )

            records = updated.data or []

            if len(records) != 1:
                return {
                    "error": (
                        "Update was not confirmed. "
                        "The record may have changed or no longer match."
                    ),
                    **add_step(
                        state,
                        "apply_reassignment",
                        "No unique updated record was returned."
                    )
                }

            return {
                "result": records[0],
                **add_step(
                    state,
                    "apply_reassignment",
                    "Database update completed."
                )
            }

        except Exception:
            return {
                "error": "Database update failed.",
                **add_step(
                    state,
                    "apply_reassignment",
                    "Database update encountered an error."
                )
            }

    # Node 6: Verify saved operator
    def verify_reassignment(state):
        try:
            response = (
                supabase.table("monitors_logistics")
                .select("_id,orderId,operator,updatedAt")
                .eq("_id", state["monitor_id"])
                .eq("orderId", state["order_id"])
                .execute()
            )

            records = response.data or []

            if len(records) != 1:
                return {
                    "error": "Unable to verify the monitoring record.",
                    **add_step(
                        state,
                        "verify_reassignment",
                        "Verification failed."
                    )
                }

            actual_operator = str(
                records[0].get("operator") or ""
            )

            if actual_operator != state["new_operator"]:
                return {
                    "error": "Saved operator does not match the approved operator.",
                    **add_step(
                        state,
                        "verify_reassignment",
                        "Operator verification failed."
                    )
                }

            return {
                "result": records[0],
                **add_step(
                    state,
                    "verify_reassignment",
                    "Database verification successful."
                )
            }

        except Exception:
            return {
                "error": "Unable to verify the database update.",
                **add_step(
                    state,
                    "verify_reassignment",
                    "Verification encountered an error."
                )
            }

    # Conditional routing
    def route_on_error(state):
        return "stop" if state.get("error") else "continue"

    def route_after_approval(state):
        return "continue" if state.get("approved") is True else "stop"

    # Build LangGraph
    builder = StateGraph(ReassignmentState)

    builder.add_node("load_shipment", load_shipment)
    builder.add_node("validate_shipment", validate_shipment)
    builder.add_node("prepare_reassignment", prepare_reassignment)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("apply_reassignment", apply_reassignment)
    builder.add_node("verify_reassignment", verify_reassignment)

    builder.add_edge(START, "load_shipment")

    builder.add_conditional_edges(
        "load_shipment",
        route_on_error,
        {"continue": "validate_shipment", "stop": END}
    )

    builder.add_conditional_edges(
        "validate_shipment",
        route_on_error,
        {"continue": "prepare_reassignment", "stop": END}
    )

    builder.add_conditional_edges(
        "prepare_reassignment",
        route_on_error,
        {"continue": "approval_gate", "stop": END}
    )

    builder.add_conditional_edges(
        "approval_gate",
        route_after_approval,
        {"continue": "apply_reassignment", "stop": END}
    )

    builder.add_conditional_edges(
        "apply_reassignment",
        route_on_error,
        {"continue": "verify_reassignment", "stop": END}
    )

    builder.add_edge("verify_reassignment", END)

    return builder.compile(checkpointer=MemorySaver())
