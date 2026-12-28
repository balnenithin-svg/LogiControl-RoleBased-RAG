from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.agent.tools import (
    create_shipment_listing_graph,
    create_shipment_listing_tool,
    extract_shipment_listing_params,
)
from app.supabase_rag import SupabaseRAG


class FakeResponse:
    def __init__(self, data):
        self.data = data


class FakeTableQuery:
    def __init__(self, table_name, db):
        self.table_name = table_name
        self.db = db
        self.filters = []
        self.in_filters = {}
        self.row_limit = None
        self.selected_columns = None

    def select(self, columns):
        self.selected_columns = columns
        self.db.selected_columns[self.table_name] = columns
        return self

    def eq(self, field, value):
        self.filters.append((field, value))
        return self

    def in_(self, field, values):
        self.in_filters[field] = set(values)
        return self

    def limit(self, count):
        self.row_limit = count
        return self

    def maybe_single(self):
        return self

    def execute(self):
        if self.table_name == "profiles":
            return FakeResponse({"role": self.db.user_role, "status": "Active"})

        if self.table_name == "orders_logistics":
            rows = list(self.db.orders)
            for field, value in self.filters:
                rows = [r for r in rows if r.get(field) == value]
            if self.row_limit is not None:
                rows = rows[: self.row_limit]
            return FakeResponse(rows)

        if self.table_name == "monitors_logistics":
            rows = list(self.db.monitors)
            for field, value in self.filters:
                rows = [r for r in rows if r.get(field) == value]
            for field, allowed in self.in_filters.items():
                rows = [r for r in rows if r.get(field) in allowed]
            return FakeResponse(rows)

        return FakeResponse([])


class FakeSupabase:
    def __init__(self, orders=None, monitors=None, user_role="dispatcher"):
        self.orders = orders or []
        self.monitors = monitors or []
        self.user_role = user_role
        self.selected_columns = {}
        self.auth = SimpleNamespace(
            get_user=lambda _token: SimpleNamespace(
                user=SimpleNamespace(
                    app_metadata={},
                    banned_until=None,
                    id="user-123",
                    email="dispatcher@example.com",
                )
            )
        )

    def table(self, name):
        return FakeTableQuery(name, self)


def make_supabase_rag(db):
    instance = SupabaseRAG.__new__(SupabaseRAG)
    instance.supabase = db
    return instance


def sample_orders():
    return [
        # 6 In Transit / Shipped orders (not delivered, no delay reason, bike allocated)
        *[
            {
                "OrderID": f"ORD10{i}",
                "isDelivered": False,
                "Delivered_at": None,
                "failureReason": "Not recorded",
                "AllocatedBikeID": f"BIKE-{i}",
                "Priority": str((i % 3) + 1),
                "updatedAt": f"2026-12-28T10:0{i}:00Z",
                "recipientName": "Sensitive Customer Name",
            }
            for i in range(1, 7)
        ],
        # 1 Delayed order
        {
            "OrderID": "ORD201",
            "isDelivered": False,
            "Delivered_at": None,
            "failureReason": "Traffic delay",
            "AllocatedBikeID": "BIKE-9",
            "Priority": "1",
            "updatedAt": "2026-12-28T11:00:00Z",
        },
        # 1 Delivered order
        {
            "OrderID": "ORD301",
            "isDelivered": True,
            "Delivered_at": "2026-12-27T15:00:00Z",
            "failureReason": "Not recorded",
            "AllocatedBikeID": "BIKE-10",
            "Priority": "2",
            "updatedAt": "2026-12-27T15:00:00Z",
        },
    ]


def sample_monitors():
    return [
        {"orderId": "ORD101", "operator": "Nicola"},
        {"orderId": "ORD102", "operator": "   "},  # blank operator -> treated as missing
        # ORD103 intentionally has no monitoring row
        {"orderId": "ORD104", "operator": "Marco"},
        {"orderId": "ORD201", "operator": "Elena"},
        {"orderId": "ORD301", "operator": "Luca"},
    ]


@pytest.mark.parametrize(
    ("status_input", "expected_ids", "expected_label"),
    [
        ("In Transit", ["ORD101", "ORD102", "ORD103", "ORD104", "ORD105"], "In Transit"),
        ("Shipped", ["ORD101", "ORD102", "ORD103", "ORD104", "ORD105"], "Shipped"),
        ("Delayed", ["ORD201"], "Delayed"),
        ("Delivered", ["ORD301"], "Delivered"),
    ],
)
def test_list_shipments_by_status_filters_correctly(
    status_input, expected_ids, expected_label
):
    db = FakeSupabase(orders=sample_orders(), monitors=sample_monitors())
    sr = make_supabase_rag(db)

    results = sr.list_shipments_by_status(status=status_input, role="dispatcher")

    assert [item["order_id"] for item in results] == expected_ids
    assert all(item["delivery_status"] == expected_label for item in results)
    # Ensure customer-sensitive columns are never selected
    selected = db.selected_columns["orders_logistics"]
    assert "recipientName" not in selected
    assert "DropOffLocation" not in selected


def test_list_shipments_respects_default_and_custom_limit():
    db = FakeSupabase(orders=sample_orders(), monitors=sample_monitors())
    sr = make_supabase_rag(db)

    default_results = sr.list_shipments_by_status(status="In Transit", role="admin")
    assert len(default_results) == 5

    limited_results = sr.list_shipments_by_status(
        status="In Transit", limit=2, role="admin"
    )
    assert len(limited_results) == 2
    assert [r["order_id"] for r in limited_results] == ["ORD101", "ORD102"]


def test_list_shipments_handles_missing_and_blank_operator():
    db = FakeSupabase(orders=sample_orders(), monitors=sample_monitors())
    sr = make_supabase_rag(db)

    results = sr.list_shipments_by_status(status="In Transit", limit=4, role="operations")
    by_id = {item["order_id"]: item for item in results}

    assert by_id["ORD101"]["operator"] == "Nicola"
    assert by_id["ORD102"]["operator"] is None
    assert by_id["ORD103"]["operator"] is None
    assert by_id["ORD104"]["operator"] == "Marco"


def test_list_shipments_rejects_invalid_inputs_and_roles():
    db = FakeSupabase(orders=sample_orders(), monitors=sample_monitors())
    sr = make_supabase_rag(db)

    with pytest.raises(ValueError, match="Unsupported delivery status"):
        sr.list_shipments_by_status(status="Lost", role="admin")

    with pytest.raises(ValueError, match="positive integer"):
        sr.list_shipments_by_status(status="In Transit", limit=0, role="admin")

    with pytest.raises(ValueError, match="Invalid user role"):
        sr.list_shipments_by_status(status="In Transit", role="guest")


def test_langgraph_tool_and_graph_invoke_without_fabrication():
    db = FakeSupabase(orders=sample_orders(), monitors=sample_monitors())
    sr = make_supabase_rag(db)

    tool = create_shipment_listing_tool(sr, role="dispatcher")
    tool_output = tool.invoke({"status": "Delayed", "limit": 5})
    assert tool_output == [
        {
            "order_id": "ORD201",
            "delivery_status": "Delayed",
            "operator": "Elena",
            "priority": "1",
        }
    ]

    graph = create_shipment_listing_graph(sr)
    state = graph.invoke({
        "question": "Show me 3 shipments currently In Transit, including Order IDs and operators",
        "role": "dispatcher",
    })
    assert len(state["shipments"]) == 3
    assert "ORD101" in state["answer"]
    assert "Nicola" in state["answer"]
    assert "Not available" in state["answer"]  # missing/blank operator


def test_natural_language_parser_does_not_hijack_policy_questions():
    assert extract_shipment_listing_params(
        "Show me 5 shipments currently In Transit, including Order IDs and operators"
    ) == {"status": "In Transit", "limit": 5}
    assert extract_shipment_listing_params("List 2 delayed orders") == {
        "status": "Delayed",
        "limit": 2,
    }
    assert extract_shipment_listing_params("What is the delivery delay SOP?") is None
    assert extract_shipment_listing_params("How should a delayed shipment be handled?") is None


def test_chat_supabase_invokes_shipment_listing_and_preserves_auth(monkeypatch):
    db = FakeSupabase(orders=sample_orders(), monitors=sample_monitors(), user_role="dispatcher")
    sr = make_supabase_rag(db)

    monkeypatch.setattr(main, "supabase", db)
    monkeypatch.setattr(
        main,
        "rag",
        SimpleNamespace(
            supabase_rag=sr,
            ask=lambda **_kwargs: (_ for _ in ()).throw(
                AssertionError("Policy RAG should not be called for shipment listing")
            ),
        ),
    )

    client = TestClient(main.app)

    # Unauthenticated request rejected
    unauth = client.post(
        "/chat/supabase",
        json={"question": "Show me 5 shipments currently In Transit"},
    )
    assert unauth.status_code in (401, 403)

    # Authenticated dispatcher request succeeds
    resp = client.post(
        "/chat/supabase",
        headers={"Authorization": "Bearer valid-token"},
        json={
            "question": "Show me 2 shipments currently In Transit, including Order IDs and operators"
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["role"] == "dispatcher"
    assert body["sources"] == ["orders_logistics", "monitors_logistics"]
    assert len(body["shipments"]) == 2
    assert body["shipments"][0]["order_id"] == "ORD101"
    assert body["shipments"][0]["operator"] == "Nicola"
    assert body["shipments"][1]["order_id"] == "ORD102"
    assert body["shipments"][1]["operator"] is None


def test_chat_supabase_empty_listing_reports_none_without_fabrication(monkeypatch):
    db = FakeSupabase(orders=[], monitors=[], user_role="customer_support")
    sr = make_supabase_rag(db)

    monkeypatch.setattr(main, "supabase", db)
    monkeypatch.setattr(main, "rag", SimpleNamespace(supabase_rag=sr))

    client = TestClient(main.app)
    resp = client.post(
        "/chat/supabase",
        headers={"Authorization": "Bearer valid-token"},
        json={"question": "Show me 5 shipments currently In Transit"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["shipments"] == []
    assert "No shipments with status 'In Transit' were found" in body["answer"]
