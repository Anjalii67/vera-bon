"""
store.py — Context Store

Why this exists:
  The judge pushes contexts (category/merchant/trigger/customer) via POST /v1/context.
  We need to store them, retrieve them during tick/reply, and track interaction history.

Design decisions:
  - Redis primary: fast, survives restarts, shared across workers
  - In-memory fallback: works on any machine without Redis (important for judge testing)
  - All keys prefixed "vera:" to avoid collisions
  - Versioning: if judge pushes version 3 of a context we already have at version 5, we ignore it
  - Interaction log: last 50 turns per merchant, used for persona building
  - Persona: learned behavior flags (likes_research, price_sensitive, etc.)
  - Rewards: bandit-style score per strategy, influences future candidate scoring
"""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)


class ContextStore:
    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        self._mem: Dict[str, str] = {}
        self._redis = None
        self._try_connect(redis_url)

    def _try_connect(self, url: str):
        try:
            import redis
            r = redis.from_url(url, decode_responses=True, socket_connect_timeout=2)
            r.ping()
            self._redis = r
            log.info("Redis connected at %s", url)
        except Exception as e:
            log.warning("Redis unavailable (%s) — using in-memory store", e)

    # ── low-level set/get (all data stored as JSON strings) ──────────────────

    def _set(self, key: str, value: str, ttl: int = 86400 * 7):
        if self._redis:
            self._redis.setex(key, ttl, value)
        else:
            self._mem[key] = value

    def _get(self, key: str) -> Optional[str]:
        if self._redis:
            return self._redis.get(key)
        return self._mem.get(key)

    def _scan(self, pattern: str) -> List[str]:
        if self._redis:
            return list(self._redis.scan_iter(pattern))
        import fnmatch
        return [k for k in self._mem if fnmatch.fnmatch(k, pattern)]

    # ── versioned context store ──────────────────────────────────────────────
    # Key format: vera:<scope>:<context_id>
    # Version key: vera:<scope>:<context_id>:ver

    def store(self, scope: str, context_id: str, version: int,
              payload: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Store a context payload. Returns (accepted, reason).
        Idempotent: same scope+id+version is a no-op.
        Rejects stale versions (version < current stored version).
        """
        key = f"vera:{scope}:{context_id}"
        ver_key = key + ":ver"
        cur_raw = self._get(ver_key)
        cur = int(cur_raw) if cur_raw else 0
        if version < cur:
            return False, f"stale: version {version} < current {cur}"
        self._set(key, json.dumps(payload))
        self._set(ver_key, str(version))
        return True, "accepted"

    def get(self, scope: str, context_id: str) -> Optional[Dict]:
        raw = self._get(f"vera:{scope}:{context_id}")
        if raw:
            try:
                return json.loads(raw)
            except Exception:
                return None
        return None

    def get_all(self, scope: str) -> Dict[str, Dict]:
        """Return all stored contexts for a scope as {context_id: payload}."""
        result = {}
        for key in self._scan(f"vera:{scope}:*"):
            if key.endswith(":ver"):
                continue
            cid = key.split(":", 2)[2]  # "vera:merchant:m001" → "m001"
            raw = self._get(key)
            if raw:
                try:
                    result[cid] = json.loads(raw)
                except Exception:
                    pass
        return result

    # ── convenience accessors ────────────────────────────────────────────────

    def get_category(self, slug: str) -> Optional[Dict]:
        return self.get("category", slug)

    def get_merchant(self, mid: str) -> Optional[Dict]:
        return self.get("merchant", mid)

    def get_trigger(self, tid: str) -> Optional[Dict]:
        return self.get("trigger", tid)

    def get_customer(self, cid: str) -> Optional[Dict]:
        return self.get("customer", cid)

    def all_merchants(self) -> Dict[str, Dict]:
        return self.get_all("merchant")

    def all_triggers(self) -> Dict[str, Dict]:
        return self.get_all("trigger")

    # ── suppression (dedup guard) ────────────────────────────────────────────
    # Prevents the same trigger from being sent twice within the TTL window.

    def suppress(self, key: str, ttl: int = 86400 * 3):
        """Mark a suppression key as used for `ttl` seconds."""
        self._set(f"vera:suppress:{key}", "1", ttl=ttl)

    def is_suppressed(self, key: str) -> bool:
        return self._get(f"vera:suppress:{key}") is not None

    # ── interaction log ──────────────────────────────────────────────────────
    # Last 50 turns per merchant. Used by BoN core for context and persona building.

    def append_interaction(self, merchant_id: str, entry: Dict):
        key = f"vera:ix:{merchant_id}"
        raw = self._get(key)
        history = json.loads(raw) if raw else []
        history.append(entry)
        self._set(key, json.dumps(history[-50:]), ttl=86400 * 30)

    def get_interactions(self, merchant_id: str) -> List[Dict]:
        raw = self._get(f"vera:ix:{merchant_id}")
        return json.loads(raw) if raw else []

    # ── persona model ────────────────────────────────────────────────────────
    # Learned behavioral flags per merchant. Written by reply_handler after each reply.

    def get_persona(self, merchant_id: str) -> Dict:
        raw = self._get(f"vera:persona:{merchant_id}")
        return json.loads(raw) if raw else {}

    def set_persona(self, merchant_id: str, persona: Dict):
        self._set(f"vera:persona:{merchant_id}", json.dumps(persona), ttl=86400 * 30)

    def update_persona(self, merchant_id: str, intent: str, strategy: str, message: str):
        """
        Update persona flags from a merchant reply.
        Called by reply_handler after every inbound message.
        """
        import re
        p = self.get_persona(merchant_id)

        if intent == "ACCEPT":
            p["quick_responder"] = True
            accepted = p.get("accepted_strategies", [])
            if strategy not in accepted:
                accepted.append(strategy)
            p["accepted_strategies"] = accepted[-10:]

        elif intent == "REJECT":
            rejected = p.get("rejected_strategies", [])
            if strategy not in rejected:
                rejected.append(strategy)
            p["rejected_strategies"] = rejected[-10:]

        elif intent == "NEGOTIATE":
            p["price_sensitive"] = True

        # Language detection
        hindi_chars = len(re.findall(r'[\u0900-\u097F]', message))
        if hindi_chars > 3:
            p["prefers_hindi"] = True

        # Research interest detection
        if any(w in message.lower() for w in ["study", "research", "data", "stats", "trial", "evidence"]):
            p["likes_research"] = True

        self.set_persona(merchant_id, p)

    # ── reward tracking (bandit-style) ───────────────────────────────────────
    # +1 per ACCEPT, +0.3 per QUESTION, -0.5 per REJECT.
    # Passed to BoN core so it can bias future candidate scoring.

    def record_reward(self, merchant_id: str, strategy: str, reward: float):
        key = f"vera:rewards:{merchant_id}"
        raw = self._get(key)
        rewards = json.loads(raw) if raw else {}
        rewards[strategy] = round(rewards.get(strategy, 0.0) + reward, 3)
        self._set(key, json.dumps(rewards), ttl=86400 * 30)

    def get_rewards(self, merchant_id: str) -> Dict[str, float]:
        raw = self._get(f"vera:rewards:{merchant_id}")
        return json.loads(raw) if raw else {}
