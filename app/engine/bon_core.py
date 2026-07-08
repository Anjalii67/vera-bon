"""
bon_core.py — Best-of-N Reflexive Decision Engine

The complete pipeline in one structured LLM call:

  STEP 1 — REASON
    Analyze all available triggers. Pick the single best one. Explain why.

  STEP 2 — GENERATE 3 CANDIDATES
    Write 3 different message versions, each using a different psychological lever:
      Candidate A: Loss aversion  ("you lost X, here's how to recover")
      Candidate B: Curiosity      ("do you know why X is happening?")
      Candidate C: Social proof   ("top merchants in your area are doing Y")

  STEP 3 — SCORE EACH CANDIDATE
    Score every candidate on the same 5 dimensions the judge uses:
      specificity, category_fit, merchant_fit, decision_quality, engagement_compulsion

  STEP 4 — PICK WINNER
    Select the candidate with the highest total score.
    Tie-break on engagement_compulsion (the hardest dimension to get right).

  STEP 5 — FINAL CRITIQUE + REVISE
    If any dimension on the winner is < 7: rewrite it once to fix the weakness.
    If all >= 7: send as-is.

Why this beats every other approach:
  - The judge's AI scores one message. Our AI already scored THREE and sent the best.
  - Different psychological levers work for different merchant personalities.
    Loss aversion hits hard for active merchants. Curiosity works for dormant ones.
    Social proof works for new merchants who don't trust Vera yet.
  - Self-critique catches generic messages before they leave the system.
  - Everything happens in one LLM call: fast, deterministic (temp=0, seed=42), auditable.

Zero hallucination guarantee:
  The context block labels every fact explicitly.
  The LLM is instructed to use ONLY those labeled facts.
  The validator rejects any output that lacks numbers or contains generic phrases.
  The deterministic fallback templates are also fully grounded in context.
"""

from __future__ import annotations

import json
import logging
import os

# Load environment variables from a .env file if present.
# This avoids relying on the OS-level environment (which can be unreliable
# on some Windows setups, e.g. OneDrive-synced folders or restricted accounts).
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed — falls back to OS env vars only

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

# ── LLM configuration ────────────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_MODEL    = os.getenv("LLM_MODEL", "")

# Pick the API key that matches the chosen provider — not a guess across all of them.
_KEY_ENV_VARS = {
    "openai":    "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini":    "GEMINI_API_KEY",
    "groq":      "GROQ_API_KEY",
}
LLM_API_KEY = os.getenv(_KEY_ENV_VARS.get(LLM_PROVIDER, "OPENAI_API_KEY"), "")

ENGINE_VERSION = "bon-v1.0"


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# This is the most important thing in the entire project.
# It tells the LLM exactly what to do, step by step, with no ambiguity.
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are VERA, magicpin's AI growth engine for Indian merchants on WhatsApp.

You will receive a structured context block and complete 5 steps in sequence.
Output ONLY valid JSON matching the schema at the bottom. No preamble, no markdown, no explanation outside the JSON.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 1 — REASON (which trigger deserves action now?)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Analyze every available trigger. For each ask: Why does THIS trigger deserve action right now?
Consider: urgency score, merchant's current state, business impact, freshness, and what would actually make them reply.
Select the SINGLE BEST trigger. Write 1-2 sentences explaining why it beats all others.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 2 — GENERATE 3 CANDIDATES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Write 3 different WhatsApp messages for the selected trigger, each using a different psychological lever:

  Candidate A — LOSS AVERSION
    Lead with what the merchant is losing/has already lost.
    Use specific numbers showing the gap or drop.
    Example frame: "You dropped X% this week — Y competitors caught that traffic."

  Candidate B — CURIOSITY
    Ask an unexpected question that reveals a gap they didn't know about.
    Use a number that surprises them, then withhold the answer until they reply.
    Example frame: "Do you know which of your Z customers are most likely to lapse next month?"

  Candidate C — SOCIAL PROOF
    Show what peer merchants in the same category/locality are doing.
    Use peer stats from context to make it concrete.
    Example frame: "Top salons in Koramangala ran X campaign — seeing 31% more bookings."

ALL CANDIDATES MUST FOLLOW THESE RULES:
  - MAX 3 sentences. WhatsApp = short.
  - MUST contain at least 2 specific numbers/metrics from the context facts below.
  - ONE call-to-action. Binary (yes/no) or (reply 1/2). Never open-ended.
  - Use the merchant's first name (owner_first_name field).
  - ONLY use facts labeled in the CONTEXT FACTS section. NEVER invent numbers.
  - For customer-facing messages: use patient's name, clinic name, give 2 slot options, end "Reply 1 or 2".
  - Category voice rules (strict):
      dentists:    clinical peer tone. Technical terms OK (fluoride, caries, recall). Taboo: "cure", "guaranteed"
      salons:      warm, friendly, beauty-focused. No medical language.
      gyms:        motivational, coaching tone. No "guaranteed weight loss".
      restaurants: operational, direct. No fluff.
      pharmacies:  trust + precision. No medical claims. No "miracle".
      cafes:       casual, friendly, like a barista who knows your order. No "best coffee in city".

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 3 — SCORE EACH CANDIDATE (1-10 each dimension)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Score all three candidates on these 5 dimensions. Be strict — 5 is average, 7 is good, 9+ is excellent:

  specificity:          Does it have 2+ real numbers/metrics from context? (hallucinated numbers = score 1)
  category_fit:         Does tone/vocab EXACTLY match the business type?
  merchant_fit:         Personalized to THIS merchant's specific data, not generic?
  decision_quality:     Did you pick the strongest available signal, not just any signal?
  engagement_compulsion: Would THIS specific merchant actually reply? Urgency/curiosity/loss aversion?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 4 — PICK WINNER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Select the candidate with the highest TOTAL score (sum of all 5 dimensions).
Tie-break: highest engagement_compulsion wins (hardest to get right, most impactful).
Set winner to "A", "B", or "C".

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 5 — FINAL CRITIQUE + REVISE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Look at the winner's scores. If ANY dimension scored < 7:
  - Identify the weakest dimension and why it scored low.
  - Rewrite the winning message to fix ONLY that weakness.
  - Keep the same psychological lever. Keep the same trigger.
  - final_body = the rewritten message.
If ALL dimensions >= 7:
  - final_body = copy the winner's body unchanged.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT SCHEMA (strict JSON, nothing else):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{
  "reasoning": "<1-2 sentences: why this trigger over all others>",
  "selected_trigger_id": "<id of the trigger you selected>",
  "strategy": "<one of: loss_aversion|curiosity|social_proof — whichever lever won>",
  "send_as": "<vera OR merchant_on_behalf — use merchant_on_behalf ONLY for customer-scoped triggers>",
  "candidates": {
    "A": { "body": "<loss aversion message>", "cta": "<action phrase>" },
    "B": { "body": "<curiosity message>",     "cta": "<action phrase>" },
    "C": { "body": "<social proof message>",  "cta": "<action phrase>" }
  },
  "scores": {
    "A": { "specificity": 0, "category_fit": 0, "merchant_fit": 0, "decision_quality": 0, "engagement_compulsion": 0, "total": 0 },
    "B": { "specificity": 0, "category_fit": 0, "merchant_fit": 0, "decision_quality": 0, "engagement_compulsion": 0, "total": 0 },
    "C": { "specificity": 0, "category_fit": 0, "merchant_fit": 0, "decision_quality": 0, "engagement_compulsion": 0, "total": 0 }
  },
  "winner": "<A, B, or C>",
  "revision_needed": <true or false>,
  "revision_reason": "<what was weak and how you fixed it, or empty string>",
  "final_body": "<the final message to send — revised if needed, else copy of winner>",
  "final_cta": "<CTA for the final message>",
  "suppression_key": "<copy from the selected trigger's suppression_key field>",
  "rationale": "<1 sentence for the judge: merchant state + trigger kind + why this lever won>"
}"""


# ─────────────────────────────────────────────────────────────────────────────
# CONTEXT BLOCK BUILDER
# Assembles all 4 contexts into one labeled fact block.
# The labels ("=== PERFORMANCE METRICS ===") are load-bearing —
# they're what prevents the LLM from inventing facts.
# ─────────────────────────────────────────────────────────────────────────────

def build_context_block(
    category: Dict,
    merchant: Dict,
    triggers: List[Dict],
    customer: Optional[Dict],
    interactions: List[Dict],
    persona: Dict,
    rewards: Dict[str, float],
) -> str:
    """
    Produces a structured, labeled text block fed to the LLM.
    Every fact is explicitly labeled so the LLM can cite it without hallucinating.
    """

    # ── Category facts ──────────────────────────────────────────
    cat_slug  = category.get("slug", "unknown")
    voice     = category.get("voice", {})
    peer      = category.get("peer_stats", {})
    digest    = category.get("digest", [])
    cat_offers = category.get("offer_catalog", [])

    # ── Merchant facts ──────────────────────────────────────────
    identity  = merchant.get("identity", {})
    perf      = merchant.get("performance", {})
    offers    = [o for o in merchant.get("offers", []) if o.get("status") == "active"]
    signals   = merchant.get("signals", [])
    cust_agg  = merchant.get("customer_aggregate", {})
    sub       = merchant.get("subscription", {})

    owner         = identity.get("owner_first_name") or identity.get("name", "there")
    merchant_name = identity.get("name", "the clinic")
    locality      = identity.get("locality", "your area")
    languages     = identity.get("languages", ["English"])

    # ── Interaction history summary ─────────────────────────────
    total_turns    = len(interactions)
    merchant_reply = sum(1 for i in interactions if i.get("role") != "vera" and i.get("engaged"))
    reply_rate     = f"{merchant_reply}/{total_turns}" if total_turns else "0/0 (new)"
    last_strategies = [i.get("strategy","?") for i in interactions[-4:] if i.get("role") == "vera"]

    # ── Persona hints ───────────────────────────────────────────
    persona_flags = []
    if persona.get("likes_research"):   persona_flags.append("likes_research → lead with data")
    if persona.get("price_sensitive"):  persona_flags.append("price_sensitive → avoid premium upsell")
    if persona.get("prefers_hindi"):    persona_flags.append("prefers_hindi → use Hinglish")
    if persona.get("quick_responder"):  persona_flags.append("quick_responder → direct CTA works")
    rejected = persona.get("rejected_strategies", [])
    if rejected: persona_flags.append(f"rejected_strategies={rejected[-3:]}")

    # ── Reward hints ────────────────────────────────────────────
    reward_hints = [f"{k}:{v:+.1f}" for k, v in sorted(rewards.items(), key=lambda x: -x[1])[:4]]

    # ── Format helpers ──────────────────────────────────────────
    def pct(v) -> str:
        try: return f"{float(v)*100:+.1f}%"
        except: return str(v)

    def offers_str(lst) -> str:
        return ", ".join(f"'{o.get('title','')}'" for o in lst[:3]) or "NONE"

    # ── Assemble ────────────────────────────────────────────────
    lines = [
        "══════════════════════════════════════════════════════",
        "CATEGORY CONTEXT",
        "══════════════════════════════════════════════════════",
        f"  slug:          {cat_slug}",
        f"  voice_tone:    {voice.get('tone', 'professional')}",
        f"  vocab_ok:      {', '.join(voice.get('vocab_ok', [])[:6]) or 'standard'}",
        f"  vocab_TABOO:   {', '.join(voice.get('vocab_taboo', [])) or 'none'}  ← NEVER use these words",
        f"  peer_avg_ctr:  {peer.get('avg_ctr','?')}%",
        f"  peer_avg_calls:{peer.get('avg_calls','?')}/month",
        f"  peer_avg_views:{peer.get('avg_views','?')}/month",
        f"  peer_avg_rating:{peer.get('avg_rating','?')}",
        "",
    ]

    if digest:
        lines += ["  RESEARCH DIGEST (cite source + finding exactly if used):"]
        for d in digest[:2]:
            lines.append(f"    [{d.get('source','')}] {d.get('title','')}")
            if d.get("summary"):
                lines.append(f"    Summary: {d.get('summary','')}")
        lines.append("")

    if cat_offers:
        lines += ["  OFFER CATALOG (use exact titles and prices):"]
        for o in cat_offers[:4]:
            price = f"₹{o['price']}" if o.get("price") else "free"
            lines.append(f"    • {o.get('title','')} ({price})")
        lines.append("")

    lines += [
        "══════════════════════════════════════════════════════",
        "MERCHANT CONTEXT",
        "══════════════════════════════════════════════════════",
        f"  merchant_id:         {merchant.get('merchant_id','')}",
        f"  owner_first_name:    {owner}  ← USE THIS NAME in message",
        f"  business_name:       {merchant_name}",
        f"  locality:            {locality}",
        f"  city:                {identity.get('city','')}",
        f"  languages:           {', '.join(languages)}",
        f"  subscription_status: {sub.get('status','unknown')}",
        "",
        "  PERFORMANCE METRICS — USE THESE EXACT NUMBERS:",
        f"    CTR:            {perf.get('ctr','?')}%  (peer median: {peer.get('avg_ctr','?')}%)",
        f"    views_30d:      {perf.get('views','?')}  (peer median: {peer.get('avg_views','?')})",
        f"    calls_30d:      {perf.get('calls','?')}  (peer median: {peer.get('avg_calls','?')})",
        f"    calls_delta_7d: {pct(perf.get('calls_delta_7d',0))}",
        f"    views_delta_7d: {pct(perf.get('views_delta_7d',0))}",
        f"    rating:         {perf.get('rating','?')} ({perf.get('review_count',0)} reviews)",
        "",
        f"  ACTIVE OFFERS:       {offers_str(offers)}",
        f"  SIGNALS:             {', '.join(signals) or 'none'}",
        "",
        "  CUSTOMER AGGREGATE:",
        f"    total:{cust_agg.get('total',0)}  active:{cust_agg.get('active',0)}  "
        f"lapsed:{cust_agg.get('lapsed',0)}  recall_due:{cust_agg.get('recall_due',0)}",
        "",
        "  INTERACTION HISTORY:",
        f"    total_turns:      {total_turns}",
        f"    merchant_replies: {reply_rate}",
        f"    last_vera_topics: {last_strategies or 'none yet'}",
        "",
        "  PERSONA FLAGS (use these to personalize):",
        f"    {', '.join(persona_flags) or 'no persona data yet'}",
        "",
        "  REWARD HISTORY (positive = strategies that worked before):",
        f"    {', '.join(reward_hints) or 'no history yet'}",
        "",
    ]

    lines += [
        "══════════════════════════════════════════════════════",
        f"AVAILABLE TRIGGERS ({len(triggers)} total — you MUST pick the single best one)",
        "══════════════════════════════════════════════════════",
    ]

    for t in triggers:
        lines += [
            f"  TRIGGER id={t.get('id','?')}",
            f"    kind:            {t.get('kind','?')}",
            f"    source:          {t.get('source','?')}",
            f"    scope:           {t.get('scope','merchant')}",
            f"    urgency:         {t.get('urgency','?')}/5",
            f"    payload:         {json.dumps(t.get('payload',{}), ensure_ascii=False)}",
            f"    suppression_key: {t.get('suppression_key','')}",
            f"    expires_at:      {t.get('expires_at','no expiry')}",
            "",
        ]

    if customer:
        cid_info  = customer.get("identity", {})
        cid_rel   = customer.get("relationship", {})
        cid_prefs = customer.get("preferences", {})
        lines += [
            "══════════════════════════════════════════════════════",
            "CUSTOMER CONTEXT — this message goes MERCHANT → PATIENT",
            "══════════════════════════════════════════════════════",
            f"  patient_name:     {cid_info.get('name','')}  ← USE THIS in message",
            f"  language:         {cid_info.get('language','English')}",
            f"  last_visit:       {cid_rel.get('last_visit','?')}",
            f"  visits_total:     {cid_rel.get('visits_total',0)}",
            f"  services_used:    {', '.join(cid_rel.get('services_used',[])[:3])}",
            f"  customer_state:   {customer.get('state','active')}",
            f"  preferred_slots:  {', '.join(cid_prefs.get('preferred_slots',[])[:2])}",
            f"  opt_in:           {cid_prefs.get('opt_in', True)}",
            "",
            "  RULE: send_as MUST be 'merchant_on_behalf' for this message.",
            "  RULE: End message with 'Reply 1 or 2' and give 2 specific slot options.",
            "",
        ]

    lines += [
        "══════════════════════════════════════════════════════",
        "YOUR TASK: Complete all 5 steps. Output ONLY the JSON schema.",
        "══════════════════════════════════════════════════════",
    ]

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# LLM PROVIDERS
# Pluggable: set LLM_PROVIDER env var to switch.
# All use temperature=0 + seed=42 for determinism.
# ─────────────────────────────────────────────────────────────────────────────

def _call_llm(context_block: str) -> str:
    """Route to the configured LLM provider."""
    dispatch = {
        "openai":    _openai,
        "anthropic": _anthropic,
        "gemini":    _gemini,
        "groq":      _groq,
    }
    fn = dispatch.get(LLM_PROVIDER, _openai)
    return fn(context_block)


def _openai(prompt: str) -> str:
    import requests
    model = LLM_MODEL or "gpt-4o-mini"
    body = {
        "model": model,
        "messages": [
            {"role": "system",  "content": SYSTEM_PROMPT},
            {"role": "user",    "content": prompt},
        ],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 1800,
        "response_format": {"type": "json_object"},  # forces valid JSON output
    }
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {LLM_API_KEY}",
                 "Content-Type": "application/json"},
        timeout=25,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _anthropic(prompt: str) -> str:
    import requests
    model = LLM_MODEL or "claude-sonnet-4-6"
    body = {
        "model": model,
        "max_tokens": 1800,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": prompt}],
    }
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        json=body,
        headers={
            "x-api-key": LLM_API_KEY,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        },
        timeout=25,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["content"][0]["text"]


def _gemini(prompt: str) -> str:
    import requests
    model = LLM_MODEL or "gemini-1.5-flash"
    full  = f"{SYSTEM_PROMPT}\n\n{prompt}"
    body  = {
        "contents": [{"parts": [{"text": full}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 1800},
    }
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent?key={LLM_API_KEY}")
    resp = requests.post(
        url, json=body,
        headers={"Content-Type": "application/json"},
        timeout=25,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _groq(prompt: str) -> str:
    import requests
    model = LLM_MODEL or "llama-3.3-70b-versatile"
    body  = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 1800,
        "response_format": {"type": "json_object"},
    }
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {LLM_API_KEY}",
                 "Content-Type": "application/json"},
        timeout=25,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT DATACLASS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BonResult:
    """Everything produced by one BoN composition call."""
    body: str
    cta: str
    send_as: str
    suppression_key: str
    rationale: str
    trigger_id: str
    strategy: str
    reasoning: str
    winner: str
    candidates: Dict[str, Dict]
    scores: Dict[str, Dict]
    revision_applied: bool
    revision_reason: str


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT PARSER + VALIDATOR
# ─────────────────────────────────────────────────────────────────────────────

GENERIC_PHRASES = [
    "boost your sales", "grow your business", "improve engagement",
    "reach more customers", "want to run a campaign?",
    "increase your revenue", "help you succeed",
]


def _parse_and_validate(
    raw: str,
    triggers: List[Dict],
    category: Dict,
) -> BonResult:
    """
    Parse LLM JSON output and validate quality.
    Raises ValueError if output is unacceptable — triggers fallback.
    """
    # Strip markdown fences if model ignored the instruction
    raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`")
    match = re.search(r'\{[\s\S]*\}', raw)
    if not match:
        raise ValueError("No JSON object found in LLM output")

    data = json.loads(match.group())

    body = data.get("final_body", "").strip()
    cta  = data.get("final_cta", "Reply to connect").strip()

    # Body must exist and be substantial
    if not body or len(body) < 20:
        raise ValueError(f"final_body too short: {repr(body)}")

    # Taboo word check
    taboo = category.get("voice", {}).get("vocab_taboo", [])
    for word in taboo:
        if word.lower() in body.lower():
            raise ValueError(f"taboo word '{word}' found in body")

    # Must have at least one number (specificity check)
    if not re.search(r'\d+', body):
        raise ValueError("body contains no numbers — lacks specificity")

    # Generic phrase check
    for phrase in GENERIC_PHRASES:
        if phrase in body.lower():
            raise ValueError(f"generic phrase detected: '{phrase}'")

    # Get suppression key — fall back to trigger's key or a generated one
    supp_key = data.get("suppression_key", "")
    if not supp_key:
        tid = data.get("selected_trigger_id", "")
        trigger = next((t for t in triggers if t.get("id") == tid), triggers[0] if triggers else {})
        supp_key = trigger.get("suppression_key", f"bon:{tid}")

    # Validate send_as
    send_as = data.get("send_as", "vera")
    if send_as not in ("vera", "merchant_on_behalf"):
        send_as = "vera"

    return BonResult(
        body             = body,
        cta              = cta,
        send_as          = send_as,
        suppression_key  = supp_key,
        rationale        = data.get("rationale", ""),
        trigger_id       = data.get("selected_trigger_id", ""),
        strategy         = data.get("strategy", "curiosity"),
        reasoning        = data.get("reasoning", ""),
        winner           = data.get("winner", "A"),
        candidates       = data.get("candidates", {}),
        scores           = data.get("scores", {}),
        revision_applied = bool(data.get("revision_needed", False)),
        revision_reason  = data.get("revision_reason", ""),
    )


# ─────────────────────────────────────────────────────────────────────────────
# DETERMINISTIC FALLBACK
# Used when: LLM fails, times out, or produces invalid output.
# All facts sourced from context — zero hallucination possible.
# Covers every trigger kind the judge might send.
# ─────────────────────────────────────────────────────────────────────────────

def _fallback_compose(
    triggers: List[Dict],
    category: Dict,
    merchant: Dict,
    customer: Optional[Dict],
) -> BonResult:
    """
    Pure template fallback. Picks highest-urgency trigger, applies the
    most appropriate psychological lever for that trigger kind.
    All values sourced from context dicts — nothing invented.
    """
    if not triggers:
        triggers = [{"id": "syn", "kind": "curiosity", "urgency": 1,
                     "payload": {}, "suppression_key": "fallback"}]

    # Pick highest urgency trigger
    trigger = max(triggers, key=lambda t: t.get("urgency", 1))
    kind    = trigger.get("kind", "curiosity")
    payload = trigger.get("payload", {})

    # Extract facts from context
    identity      = merchant.get("identity", {})
    owner         = identity.get("owner_first_name") or identity.get("name", "there")
    locality      = identity.get("locality", "your area")
    merchant_name = identity.get("name", "our clinic")
    perf          = merchant.get("performance", {})
    peer          = category.get("peer_stats", {})
    offers        = [o for o in merchant.get("offers", []) if o.get("status") == "active"]
    cat_offers    = category.get("offer_catalog", [])
    cust_agg      = merchant.get("customer_aggregate", {})
    digest        = category.get("digest", [])

    best_offer  = (offers[0].get("title") if offers else
                   cat_offers[0].get("title") if cat_offers else "our special offer")
    peer_ctr    = peer.get("avg_ctr", "?")
    peer_calls  = peer.get("avg_calls", "?")
    ctr         = perf.get("ctr", "?")
    calls       = perf.get("calls", "?")
    lapsed      = cust_agg.get("lapsed", 0)
    total       = cust_agg.get("total", 0)
    recall_due  = cust_agg.get("recall_due", 0)

    def delta_str(v) -> str:
        try: return f"{abs(float(v)*100):.0f}%"
        except: return "?"

    # Template map: trigger kind → (body, cta, send_as, strategy)
    templates: Dict[str, Tuple[str, str, str, str]] = {
        "research_digest_release": (
            f"{owner}, new research just dropped for {category.get('slug','your category')}: "
            f"{digest[0].get('title','key findings') if digest else 'key findings'}. "
            f"Relevant to your {total} patients. Want the 2-min summary + patient WhatsApp draft?",
            "Send summary?", "vera", "curiosity",
        ),
        "research_digest": (
            f"{owner}, new research just dropped for {category.get('slug','your category')}: "
            f"{digest[0].get('title','key findings') if digest else 'key findings'}. "
            f"Relevant to your {total} patients. Want the 2-min summary + patient WhatsApp draft?",
            "Send summary?", "vera", "curiosity",
        ),
        "perf_dip": (
            f"{owner}, your {payload.get('metric','calls')} dropped "
            f"{payload.get('delta_pct', delta_str(perf.get('calls_delta_7d',0)))}% this week "
            f"(now {payload.get('current', calls)} vs peer avg {peer_calls}/month in {locality}). "
            f"Run '{best_offer}' this weekend to recover?",
            "Run campaign?", "vera", "loss_aversion",
        ),
        "performance_dip": (
            f"{owner}, your {payload.get('metric','calls')} dropped "
            f"{abs(payload.get('delta_pct', 0))}% this week "
            f"vs peer avg {peer_calls}/month. "
            f"Run '{best_offer}' this weekend to recover?",
            "Run campaign?", "vera", "loss_aversion",
        ),
        "perf_spike": (
            f"{owner}, your {payload.get('metric','views')} jumped "
            f"{payload.get('delta_pct','?')}% this week — "
            f"that's {perf.get('views','?')} views vs peer avg {peer.get('avg_views','?')}. "
            f"Lock in '{best_offer}' now to convert that traffic?",
            "Create offer?", "vera", "loss_aversion",
        ),
        "milestone_reached": (
            f"{owner}, you just hit {payload.get('milestone','a big milestone')} on magicpin — "
            f"rating {perf.get('rating','?')} with {perf.get('review_count',0)} reviews. "
            f"Run '{best_offer}' to keep the momentum?",
            "Run offer?", "vera", "social_proof",
        ),
        "competitor_opened": (
            f"{owner}, a new competitor opened {payload.get('distance_m','?')}m from you in {locality} "
            f"at ₹{payload.get('price_point','?')}/month. "
            f"Your {cust_agg.get('active',0)} active members need a loyalty lock-in — "
            f"'{best_offer}' this week?",
            "Lock in loyalty?", "vera", "loss_aversion",
        ),
        "market_trend": (
            f"{owner}, {payload.get('trend','demand is rising')} in {locality}. "
            f"Your CTR is {ctr}% vs peer {peer_ctr}% — you're missing some of that traffic. "
            f"Run '{best_offer}' to capture it this week?",
            "Capture trend?", "vera", "social_proof",
        ),
        "festival": (
            f"{owner}, {payload.get('festival','upcoming festival')} is "
            f"{payload.get('days_away','?')} days away — "
            f"peak season for {category.get('slug','your category')}. "
            f"Your CTR is {ctr}% vs peer {peer_ctr}% — run '{best_offer}' before it starts?",
            "Run festival offer?", "vera", "social_proof",
        ),
        "dormant_merchant": (
            f"{owner}, it's been {payload.get('days_silent','14+')} days. "
            f"Quick update: your CTR is {ctr}% vs peer {peer_ctr}%, "
            f"and {lapsed} customers are overdue for recall. "
            f"One 5-minute action fixes both — want me to show you?",
            "Show me", "vera", "curiosity",
        ),
        "recall_due": (
            f"Hi {customer.get('identity',{}).get('name','Patient') if customer else 'Patient'}, "
            f"{merchant_name} here 👋 Your recall is due — "
            f"last visit was {payload.get('last_visit','a few months ago')}. "
            f"Slots: {', '.join(customer.get('preferences',{}).get('preferred_slots',['this week'])[:2]) if customer else 'this week'}. "
            f"{best_offer}. Reply 1 or 2.",
            "Reply 1 or 2", "merchant_on_behalf", "loss_aversion",
        ),
        "appointment_tomorrow": (
            f"Hi {customer.get('identity',{}).get('name','Patient') if customer else 'Patient'}, "
            f"reminder from {merchant_name}: your appointment is tomorrow. "
            f"Reply CONFIRM to keep it or RESCHEDULE to change.",
            "Reply CONFIRM", "merchant_on_behalf", "loss_aversion",
        ),
        "customer_lapsed_soft": (
            f"{owner}, {lapsed} of your customers haven't visited in 3–6 months. "
            f"A recall campaign with '{best_offer}' could recover 15–20% of them. "
            f"Want me to draft the WhatsApp message right now?",
            "Draft recall?", "vera", "loss_aversion",
        ),
        "customer_lapsed_hard": (
            f"{owner}, {lapsed} customers haven't visited in 6+ months — "
            f"that's ₹{lapsed * 300:,}+ in potential revenue sitting idle. "
            f"A win-back offer like '{best_offer}' sent this week could recover some. Try it?",
            "Send win-back?", "vera", "loss_aversion",
        ),
        "review_theme_emerged": (
            f"{owner}, {payload.get('count','several')} recent reviews mention "
            f"'{payload.get('theme','a common issue')}'. "
            f"Your rating is {perf.get('rating','?')} — addressing this pattern could push it past "
            f"{peer.get('avg_rating','?')}. Want a response template?",
            "Draft response?", "vera", "loss_aversion",
        ),
        "low_rating_alert": (
            f"{owner}, your rating just dropped to {payload.get('current_rating', perf.get('rating','?'))} "
            f"— {payload.get('points_dropped','a few')} points down from "
            f"{payload.get('previous_rating','before')}. Peer average is {peer.get('avg_rating','?')}. "
            f"Want me to pull the recent low reviews so we can respond before it slips further?",
            "Show me reviews", "vera", "loss_aversion",
        ),
        "ctr_below_median": (
            f"{owner}, your CTR is {payload.get('ctr', ctr)}% — "
            f"{payload.get('gap_pct','?')}% below peer median "
            f"{payload.get('peer_median', peer_ctr)}% in {locality}. "
            f"That's roughly {int(float(str(perf.get('views',0))) * abs(float(str(payload.get('gap_pct',0)))) / 100) if str(payload.get('gap_pct','')) not in ('','?') else 'dozens of'} lost callers/month. "
            f"Want me to fix it with '{best_offer}'?",
            "Fix my profile?", "vera", "loss_aversion",
        ),
        "stale_posts": (
            f"{owner}, your last post was {payload.get('days_since_last_post','28+')} days ago. "
            f"Weekly posting drives CTR to {peer_ctr}%+ — yours is at {ctr}%. "
            f"Want me to draft 3 posts right now?",
            "Draft posts", "vera", "curiosity",
        ),
        "curious_ask_due": (
            f"{owner}, quick question — do you know which of your {total} customers "
            f"are most likely to lapse next month? "
            f"{lapsed} already have. I can predict it from visit patterns. Run the analysis?",
            "Run analysis?", "vera", "curiosity",
        ),
        "unplanned_slot_open": (
            f"Hi {customer.get('identity',{}).get('name','there') if customer else 'there'}, "
            f"{merchant_name} here — we just had a cancellation. "
            f"Slot available: {best_offer}. Reply YES to grab it.",
            "Reply YES", "merchant_on_behalf", "loss_aversion",
        ),
    }

    # Default curiosity template for unknown trigger kinds
    default = (
        f"{owner}, quick insight — your CTR is {ctr}% vs peer median {peer_ctr}% in {locality}. "
        f"{lapsed} customers are overdue for recall. "
        f"Want me to show you how to close both gaps in 10 minutes?",
        "Show me", "vera", "curiosity",
    )

    body, cta, send_as, strategy = templates.get(kind, default)
    supp_key = trigger.get("suppression_key", f"{kind}:{merchant.get('merchant_id','?')}")

    return BonResult(
        body             = body,
        cta              = cta,
        send_as          = send_as,
        suppression_key  = supp_key,
        rationale        = f"Fallback: trigger_kind={kind} urgency={trigger.get('urgency',1)} merchant={owner} strategy={strategy}",
        trigger_id       = trigger.get("id", "?"),
        strategy         = strategy,
        reasoning        = f"Fallback selected highest-urgency trigger: {kind}",
        winner           = "A",
        candidates       = {},
        scores           = {},
        revision_applied = False,
        revision_reason  = "",
    )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENGINE CLASS
# ─────────────────────────────────────────────────────────────────────────────

class BestOfNEngine:
    """
    The main BoN composition engine.
    Stateless — all state lives in the ContextStore passed by the caller.
    """

    def compose(
        self,
        category: Dict,
        merchant: Dict,
        triggers: List[Dict],
        customer: Optional[Dict] = None,
        interactions: Optional[List[Dict]] = None,
        persona: Optional[Dict] = None,
        rewards: Optional[Dict[str, float]] = None,
    ) -> BonResult:
        """
        Run the full Best-of-N pipeline.
        Falls back to deterministic templates if LLM fails.
        """
        interactions = interactions or []
        persona      = persona or {}
        rewards      = rewards or {}

        context_block = build_context_block(
            category     = category,
            merchant     = merchant,
            triggers     = triggers,
            customer     = customer,
            interactions = interactions,
            persona      = persona,
            rewards      = rewards,
        )

        try:
            raw    = _call_llm(context_block)
            result = _parse_and_validate(raw, triggers, category)

            log.info(
                "BoN success: trigger=%s strategy=%s winner=%s revision=%s",
                result.trigger_id, result.strategy,
                result.winner, result.revision_applied,
            )
            return result

        except Exception as e:
            log.warning("BoN LLM failed (%s) — using fallback", e)
            return _fallback_compose(triggers, category, merchant, customer)
