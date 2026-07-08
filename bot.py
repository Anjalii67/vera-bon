"""
bot.py — Standalone compose() function

The judge calls this directly:
  from bot import compose
  result = compose(category, merchant, trigger, customer=None)

Returns:
  {
    "body":            str,   # the WhatsApp message
    "cta":             str,   # call-to-action phrase
    "send_as":         str,   # "vera" | "merchant_on_behalf"
    "suppression_key": str,   # dedup key
    "rationale":       str,   # why this message was chosen
  }

This wraps the full Best-of-N engine.
Uses Redis if available, in-memory store otherwise.
"""

import json
import logging
import os
from typing import Any, Dict, Optional

from app.memory.store import ContextStore
from app.engine.bon_core import BestOfNEngine

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# Singletons — created once per process
_store  = ContextStore(redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"))
_engine = BestOfNEngine()


def compose(
    category: Dict[str, Any],
    merchant: Dict[str, Any],
    trigger:  Dict[str, Any],
    customer: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Core composition function.

    Args:
        category: CategoryContext dict
        merchant: MerchantContext dict
        trigger:  TriggerContext dict
        customer: CustomerContext dict (optional — only for customer-scoped triggers)

    Returns:
        dict with keys: body, cta, send_as, suppression_key, rationale
    """
    mid          = merchant.get("merchant_id", merchant.get("id", "unknown"))
    interactions = _store.get_interactions(mid)
    persona      = _store.get_persona(mid)
    rewards      = _store.get_rewards(mid)

    result = _engine.compose(
        category     = category,
        merchant     = merchant,
        triggers     = [trigger],   # single trigger from the judge
        customer     = customer,
        interactions = interactions,
        persona      = persona,
        rewards      = rewards,
    )

    return {
        "body":            result.body,
        "cta":             result.cta,
        "send_as":         result.send_as,
        "suppression_key": result.suppression_key,
        "rationale":       result.rationale,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke test — run: python bot.py
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    result = compose(
        category = {
            "slug": "dentists",
            "voice": {
                "tone": "clinical-peer",
                "vocab_ok":    ["fluoride", "caries", "recall", "scaling"],
                "vocab_taboo": ["cure", "guaranteed", "permanent"],
            },
            "peer_stats": {
                "avg_ctr": 3.0, "avg_calls": 25,
                "avg_views": 600, "avg_rating": 4.3,
            },
            "offer_catalog": [
                {"title": "Dental Cleaning @ ₹299", "price": 299},
                {"title": "Dental Check-up @ ₹199", "price": 199},
            ],
            "digest": [{
                "title":   "JIDA Oct trial: 3-month fluoride recall cuts caries 38%",
                "source":  "JIDA Oct 2026 p.14",
                "summary": "2,100-patient RCT showed 3-month recall reduces caries recurrence 38% vs 6-month.",
            }],
        },
        merchant = {
            "merchant_id":    "m_demo_001",
            "category_slug":  "dentists",
            "identity": {
                "name":              "Dr. Meera Dental Clinic",
                "owner_first_name":  "Meera",
                "locality":          "Lajpat Nagar",
                "city":              "Delhi",
                "languages":         ["English", "Hindi"],
            },
            "performance": {
                "ctr":            2.1,
                "views":          480,
                "calls":          18,
                "calls_delta_7d": -0.12,
                "views_delta_7d": -0.08,
                "rating":         4.4,
                "review_count":   62,
            },
            "offers": [
                {"id": "o1", "title": "Dental Cleaning @ ₹299", "price": 299, "status": "active"}
            ],
            "signals": ["ctr_below_peer_median", "stale_posts"],
            "customer_aggregate": {
                "total": 210, "active": 132, "lapsed": 78, "recall_due": 23,
            },
        },
        trigger = {
            "id":              "t_demo_001",
            "kind":            "research_digest_release",
            "scope":           "merchant",
            "source":          "external",
            "urgency":         2,
            "payload":         {"digest_week": "2026-W25"},
            "suppression_key": "research:dentists:2026-W25",
        },
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))
