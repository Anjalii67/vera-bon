"""
models/__init__.py — All Pydantic schemas

Why this file exists:
  FastAPI uses these to validate every request body and serialize every response.
  If the judge sends malformed JSON, FastAPI returns a 422 automatically.
  If our engine returns a wrong type, Pydantic catches it before it reaches the judge.

Every schema here maps 1:1 to an API endpoint contract.
"""

from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────
# POST /v1/context
# Judge pushes category / merchant / trigger / customer contexts.
# ─────────────────────────────────────────────────────────────────

class ContextRequest(BaseModel):
    scope: str                          # "category" | "merchant" | "trigger" | "customer"
    context_id: str                     # slug / merchant_id / trigger_id / customer_id
    version: int = 1                    # monotonically increasing — we reject stale versions
    payload: Dict[str, Any]            # raw context dict (we store as-is)
    delivered_at: Optional[str] = None # ISO timestamp from judge, informational only

class ContextResponse(BaseModel):
    accepted: bool
    scope: str
    context_id: str
    version: int


# ─────────────────────────────────────────────────────────────────
# POST /v1/tick
# Judge calls this every ~5 simulated minutes.
# We decide which messages to send proactively.
# ─────────────────────────────────────────────────────────────────

class TickRequest(BaseModel):
    now: str = ""                           # simulated current time (ISO)
    available_triggers: List[str] = []      # trigger IDs the judge wants us to consider

class TickAction(BaseModel):
    """One outbound message action returned by the tick engine."""
    action: str = "send"
    body: str = ""
    cta: str = ""
    send_as: str = "vera"                   # "vera" | "merchant_on_behalf"
    suppression_key: str = ""
    rationale: str = ""
    merchant_id: str = ""
    customer_id: Optional[str] = None
    trigger_id: str = ""

class TickResponse(BaseModel):
    actions: List[TickAction] = []


# ─────────────────────────────────────────────────────────────────
# POST /v1/reply
# Merchant (or customer) replied to a Vera message.
# We must classify intent and respond.
# ─────────────────────────────────────────────────────────────────

class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    from_role: str = "merchant"         # "merchant" | "customer"
    message: str
    received_at: Optional[str] = None
    turn_number: int = 1

class ReplyResponse(BaseModel):
    action: Literal["send", "wait", "end"] = "send"
    body: str = ""
    cta: str = ""
    send_as: str = "vera"
    wait_seconds: int = 0
    rationale: str = ""


# ─────────────────────────────────────────────────────────────────
# GET /v1/healthz  +  GET /v1/metadata
# Simple status endpoints. Judge pings these first.
# ─────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    engine: str = "vera-bon"
    version: str = "1.0.0"

class MetadataResponse(BaseModel):
    team_name: str
    model: str
    version: str
    approach: str
    key_differentiator: str
