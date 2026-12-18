
import os
import re
import json
from datetime import datetime, timedelta, timezone
from threading import Lock
from uuid import uuid4

import jwt
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from langgraph.types import Command

from .rag import RoleBasedRAG
from .agent.auth import authenticate_supabase_user
from .agent.workflow import create_agent_graph

# Load environment variables
load_dotenv()

# FastAPI application
app = FastAPI(
    title="LogiControl Role-Based RAG API",
    description="AI Logistics Control Tower and Customer Operations API",
    version="1.3.0"
)
# Allow credentialed browser requests only from explicitly configured origins.
configured_frontend_origins = os.getenv("FRONTEND_ORIGINS", "")
allowed_frontend_origins = [
    origin.strip().rstrip("/")
    for origin in configured_frontend_origins.split(",")
    if origin.strip()
]
if "http://localhost:3000" not in allowed_frontend_origins:
    allowed_frontend_origins.append("http://localhost:3000")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_frontend_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# JWT configuration
SECRET_KEY = os.getenv("JWT_SECRET_KEY")
ALGORITHM = "HS256"
TOKEN_EXPIRY_HOURS = 2

if not SECRET_KEY:
    raise RuntimeError("JWT_SECRET_KEY is missing")

security = HTTPBearer()

# Initialize RAG system
rag = RoleBasedRAG()
supabase = rag.supabase_rag.supabase
agent_graph = create_agent_graph(supabase)

# Existing Railway login users
USERS = {
    "admin": {
        "password": os.getenv("ADMIN_PASSWORD"),
        "role": "admin"
    },
    "operations": {
        "password": os.getenv("OPERATIONS_PASSWORD"),
        "role": "operations"
    },
    "dispatcher": {
        "password": os.getenv("DISPATCHER_PASSWORD"),
        "role": "dispatcher"
    },
    "support": {
        "password": os.getenv("SUPPORT_PASSWORD"),
        "role": "customer_support"
    }
}

ALLOWED_ROLES = {
    "admin",
    "operations",
    "dispatcher",
    "customer_support"
}
AGENT_ALLOWED_ROLES = {
    "admin",
    "operations",
    "dispatcher"
}

pending_agent_workflows = {}
pending_agent_workflows_lock = Lock()


# Request models
class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

class AgentReassignmentRequest(BaseModel):
    order_id: str = Field(min_length=1, max_length=100)
    new_operator: str = Field(min_length=1, max_length=150)


class AgentDecisionRequest(BaseModel):
    approved: bool


# Create Railway JWT
def create_token(username: str, role: str):
    payload = {
        "sub": username,
        "role": role,
        "exp": datetime.now(timezone.utc)
        + timedelta(hours=TOKEN_EXPIRY_HOURS)
    }

    return jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM
    )


# Verify Railway JWT
def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=[ALGORITHM]
        )

        username = payload.get("sub")
        role = payload.get("role")

        user = USERS.get(username)

        if not user or user["role"] != role:
            raise HTTPException(
                status_code=401,
                detail="Invalid user or role"
            )

        if not user["password"]:
            raise HTTPException(
                status_code=401,
                detail="User account is not configured"
            )

        return {
            "username": username,
            "role": role
        }

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=401,
            detail="Token has expired. Please log in again."
        )

    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token"
        )


# Authenticate Supabase users for agent endpoints
def get_agent_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    user = authenticate_supabase_user(
        supabase,
        credentials.credentials,
        ALLOWED_ROLES
    )

    if user["role"] not in AGENT_ALLOWED_ROLES:
        raise HTTPException(
            status_code=403,
            detail="Your role is not allowed to use reassignment actions."
        )

    return user

# Extract an order ID such as ORD078 or ORD490
def extract_order_id(question: str):
    match = re.search(r"\bORD\d+\b", question, re.IGNORECASE)
    return match.group(0).upper() if match else None


# Convert GPS locations into a consistent list
def normalize_gps_locations(value):
    if not value:
        return []

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return []

    if isinstance(value, dict):
        value = [value]

    if not isinstance(value, list):
        return []

    return [
        item for item in value
        if isinstance(item, dict)
    ]


# Find the latest recorded GPS entry
def get_latest_gps(monitoring_records):
    gps_entries = []

    for record in monitoring_records:
        locations = normalize_gps_locations(
            record.get("locations")
        )

        for location in locations:
            timestamp = location.get("timestamp")

            if not timestamp:
                continue

            try:
                parsed_timestamp = datetime.fromisoformat(
                    str(timestamp).replace("Z", "+00:00")
                )

                if parsed_timestamp.tzinfo is None:
                    parsed_timestamp = parsed_timestamp.replace(
                        tzinfo=timezone.utc
                    )

                gps_entries.append({
                    "timestamp": parsed_timestamp,
                    "coordinates": location.get("coordinates"),
                    "accuracy": location.get("accuracy"),
                    "operator": record.get("operator")
                })

            except (ValueError, TypeError):
                continue

    if not gps_entries:
        return None

    latest = max(
        gps_entries,
        key=lambda item: item["timestamp"]
    )

    return {
        "coordinates": latest["coordinates"],
        "timestamp": latest["timestamp"].isoformat(),
        "accuracy": latest["accuracy"],
        "operator": latest["operator"]
    }


# Build a shipment response using Supabase records
def build_shipment_answer(order_id: str):
    try:
        result = rag.supabase_rag.get_shipment(order_id)

    except Exception as error:
        print("Shipment lookup error:", repr(error))

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve shipment information right now."
        )

    if not result:
        return {
            "answer": (
                f"I could not find shipment {order_id} "
                "in the shipment database. Please check the Order ID."
            ),
            "sources": ["orders_logistics"],
            "source_details": [],
            "shipment": None
        }

    shipment = result["shipment"]
    monitoring_records = result.get("monitoring", [])

    latest_gps = get_latest_gps(monitoring_records)

    delivered_value = shipment.get("isDelivered")

    if isinstance(delivered_value, bool):
        delivery_status = (
            "Delivered" if delivered_value else "Not marked as delivered"
        )
    else:
        delivery_status = (
            str(delivered_value)
            if delivered_value is not None
            else "Not available"
        )

    shipment_details = {
        "order_id": shipment.get("OrderID"),
        "pickup_location": shipment.get("PickUpLocation"),
        "dropoff_location": shipment.get("DropOffLocation"),
        "delivery_status": delivery_status,
        "delivered_at": shipment.get("Delivered_at"),
        "priority": shipment.get("Priority"),
        "recipient_name": shipment.get("recipientName"),
        "failure_reason": shipment.get("failureReason"),
        "last_updated": shipment.get("updatedAt"),
        "latest_gps": latest_gps
    }

    answer_lines = [
        f"Shipment information for {order_id}",
        "",
        f"Pickup location: {shipment_details['pickup_location'] or 'Not available'}",
        f"Drop-off location: {shipment_details['dropoff_location'] or 'Not available'}",
        f"Delivery status: {delivery_status}",
        f"Delivered at: {shipment_details['delivered_at'] or 'Not available'}",
        f"Priority: {shipment_details['priority'] or 'Not available'}"
    ]

    if latest_gps:
        answer_lines.extend([
            "",
            "Latest recorded GPS information:",
            f"Coordinates: {latest_gps['coordinates'] or 'Not available'}",
            f"Recorded at: {latest_gps['timestamp']}",
            (
                f"GPS accuracy: {latest_gps['accuracy']}"
                if latest_gps["accuracy"] is not None
                and float(latest_gps["accuracy"]) < 100
                else (
                    "GPS accuracy: Unreliable "
                    f"(reported value: {latest_gps['accuracy']})"
                )
            ),
            f"Operator: {latest_gps['operator'] or 'Not available'}",
            "",
            "Note: This is the latest recorded GPS location, not necessarily a live location."
        ])
    else:
        answer_lines.extend([
            "",
            "GPS information: No valid GPS records were found for this order."
        ])

    if shipment_details["failure_reason"]:
        answer_lines.extend([
            "",
            f"Previously recorded delivery issue: {shipment_details['failure_reason']}"
        ])

    return {
        "answer": "\n".join(answer_lines),
        "sources": [
            "orders_logistics",
            "monitors_logistics"
        ],
        "source_details": [],
        "shipment": shipment_details
    }


# Health check
@app.get("/")
def home():
    return {
        "message": "LogiControl Role-Based RAG API is running",
        "status": "healthy"
    }


# Existing Railway login
@app.post("/login")
def login(request: LoginRequest):

    username = request.username.strip().lower()
    user = USERS.get(username)

    if not user or not user["password"]:
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials or account not configured"
        )

    if request.password != user["password"]:
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials"
        )

    token = create_token(username, user["role"])

    return {
        "access_token": token,
        "token_type": "bearer",
        "username": username,
        "role": user["role"],
        "expires_in": TOKEN_EXPIRY_HOURS * 3600
    }


# Existing Railway JWT-based RAG chat
@app.post("/chat")
def chat(
    request: ChatRequest,
    current_user: dict = Depends(get_current_user)
):
    try:
        order_id = extract_order_id(request.question)

        if order_id:
            result = build_shipment_answer(order_id)

            return {
                "username": current_user["username"],
                "role": current_user["role"],
                **result
            }

        result = rag.ask(
            question=request.question,
            role=current_user["role"]
        )

        return {
            "username": current_user["username"],
            "role": current_user["role"],
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        print("RAG processing error:", repr(error))

        raise HTTPException(
            status_code=500,
            detail="Unable to process the RAG query"
        )


# Supabase-authenticated RAG and shipment chat
@app.post("/chat/supabase")
def chat_with_supabase_auth(
    request: ChatRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):

    # Step 1: Verify Supabase access token
    try:
        auth_response = supabase.auth.get_user(
            credentials.credentials
        )
        auth_user = auth_response.user

    except Exception as error:
        print("Supabase authentication error:", repr(error))

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired Supabase session"
        )

    if not auth_user:
        raise HTTPException(
            status_code=401,
            detail="Supabase user could not be verified"
        )

    # Step 2: Check account metadata
    app_metadata = getattr(auth_user, "app_metadata", {}) or {}

    if str(app_metadata.get("status", "")).lower() == "inactive":
        raise HTTPException(
            status_code=403,
            detail="This account has been deactivated"
        )

    banned_until = getattr(auth_user, "banned_until", None)

    if banned_until:
        try:
            banned_time = datetime.fromisoformat(
                str(banned_until).replace("Z", "+00:00")
            )

            if banned_time.tzinfo is None:
                banned_time = banned_time.replace(
                    tzinfo=timezone.utc
                )

            if banned_time > datetime.now(timezone.utc):
                raise HTTPException(
                    status_code=403,
                    detail="This account is currently suspended"
                )

        except ValueError:
            raise HTTPException(
                status_code=401,
                detail="Unable to validate account suspension status"
            )

    # Step 3: Retrieve authoritative role from Supabase
    try:
        profile_response = (
            supabase
            .table("profiles")
            .select("role")
            .eq("id", str(auth_user.id))
            .maybe_single()
            .execute()
        )

        profile = profile_response.data

    except Exception as error:
        print("Supabase profile lookup error:", repr(error))

        raise HTTPException(
            status_code=503,
            detail="Unable to verify user profile"
        )

    if not profile:
        raise HTTPException(
            status_code=403,
            detail="User profile not found"
        )

    # Step 4: Validate database role
    role = profile.get("role")

    if role not in ALLOWED_ROLES:
        raise HTTPException(
            status_code=403,
            detail="Invalid or unauthorized user role"
        )

    # Step 5: Detect order ID and retrieve shipment data
    order_id = extract_order_id(request.question)

    if order_id:
        # Shipment lookup is available to authenticated roles.
        result = build_shipment_answer(order_id)

        return {
            "username": auth_user.email or str(auth_user.id),
            "role": role,
            **result
        }

    # Step 6: Normal role-filtered RAG for other questions
    try:
        result = rag.ask(
            question=request.question,
            role=role
        )

        return {
            "username": auth_user.email or str(auth_user.id),
            "role": role,
            "answer": result["answer"],
            "sources": result["sources"],
            "source_details": result.get("source_details", [])
        }

    except ValueError as error:
        print("Supabase RAG validation error:", repr(error))

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        print("Supabase RAG processing error:", repr(error))

        error_message = f"{error} {error.__cause__ or ''}".lower()

        if any(term in error_message for term in [
            "503",
            "unavailable",
            "high demand",
            "429",
            "resource exhausted",
            "rate limit"
        ]):
            raise HTTPException(
                status_code=503,
                detail="AI service is temporarily unavailable. Please try again shortly."
            )

        raise HTTPException(
            status_code=500,
            detail="Unable to process the Supabase RAG query"
        )


# Start a delayed-shipment reassignment workflow
@app.post("/agent/reassign/start")
def start_agent_reassignment(
    request: AgentReassignmentRequest,
    current_user: dict = Depends(get_agent_user)
):
    order_id = request.order_id.strip()
    new_operator = request.new_operator.strip()

    if not order_id or not new_operator:
        raise HTTPException(
            status_code=400,
            detail="Order ID and new operator are required."
        )

    thread_id = str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:
        result = agent_graph.invoke(
            {
                "order_id": order_id,
                "new_operator": new_operator,
                "user_id": current_user["user_id"],
                "role": current_user["role"]
            },
            config
        )

    except Exception:
        # Avoid logging exception payloads from database/client libraries.
        print("Agent workflow start failed.")

        raise HTTPException(
            status_code=500,
            detail="Unable to start the reassignment workflow."
        )

    interruptions = result.get("__interrupt__", [])

    if interruptions:
        interrupt_value = interruptions[0].value

        pending_agent_workflows[thread_id] = {
            "user_id": current_user["user_id"],
            "username": current_user["username"],
            "role": current_user["role"]
        }

        return {
            "status": "awaiting_approval",
            "thread_id": thread_id,
            "order_id": interrupt_value.get("order_id"),
            "current_operator": interrupt_value.get("current_operator"),
            "proposed_operator": interrupt_value.get("proposed_operator"),
            "approval_message": interrupt_value.get("message"),
            "approval": interrupt_value,
            "steps": result.get("steps", [])
        }

    if result.get("error"):
        return {
            "status": "failed",
            "thread_id": thread_id,
            "error": result["error"],
            "steps": result.get("steps", [])
        }

    # A start call must pause at the approval gate. Never imply success if
    # the graph returned without an approval interrupt or verified result.
    if not result.get("result"):
        return {
            "status": "failed",
            "thread_id": thread_id,
            "error": "The workflow ended without a verified reassignment.",
            "steps": result.get("steps", [])
        }

    return {
        "status": "completed",
        "thread_id": thread_id,
        "result": result.get("result"),
        "steps": result.get("steps", [])
    }


# Approve or reject a pending reassignment
@app.post("/agent/reassign/{thread_id}/decision")
def decide_agent_reassignment(
    thread_id: str,
    request: AgentDecisionRequest,
    current_user: dict = Depends(get_agent_user)
):
    # Serialize decisions within this API process. A second decision for the
    # same thread will observe the removed registry entry after the first
    # resume completes, instead of attempting a duplicate resume.
    with pending_agent_workflows_lock:
        pending = pending_agent_workflows.get(thread_id)

        if not pending:
            raise HTTPException(
                status_code=404,
                detail="Pending workflow not found or expired."
            )

        if pending["user_id"] != current_user["user_id"]:
            raise HTTPException(
                status_code=403,
                detail="You are not authorized to decide this workflow."
            )

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        try:
            result = agent_graph.invoke(
                Command(resume={"approved": request.approved}),
                config
            )
        except Exception:
            # Avoid logging exception payloads from database/client libraries.
            print("Agent approval decision failed.")
            raise HTTPException(
                status_code=500,
                detail="Unable to process the approval decision."
            )

        interruptions = result.get("__interrupt__", [])

        if interruptions:
            interrupt_value = interruptions[0].value
            return {
                "status": "awaiting_approval",
                "thread_id": thread_id,
                "order_id": interrupt_value.get("order_id"),
                "current_operator": interrupt_value.get("current_operator"),
                "proposed_operator": interrupt_value.get("proposed_operator"),
                "approval_message": interrupt_value.get("message"),
                "approval": interrupt_value,
                "steps": result.get("steps", [])
            }

        pending_agent_workflows.pop(thread_id, None)

    if result.get("error"):
        return {
            "status": "rejected" if not request.approved else "failed",
            "thread_id": thread_id,
            "error": result["error"],
            "steps": result.get("steps", [])
        }

    if not request.approved:
        return {
            "status": "rejected",
            "thread_id": thread_id,
            "message": "Reassignment was rejected. No database update was requested.",
            "steps": result.get("steps", [])
        }

    if not result.get("result"):
        return {
            "status": "failed",
            "thread_id": thread_id,
            "error": "No verified reassignment result was returned.",
            "steps": result.get("steps", [])
        }

    return {
        "status": "completed",
        "thread_id": thread_id,
        "result": result.get("result"),
        "order_id": result.get("result", {}).get("orderId"),
        "current_operator": result.get("result", {}).get("operator"),
        "proposed_operator": result.get("result", {}).get("operator"),
        "steps": result.get("steps", [])
    }
