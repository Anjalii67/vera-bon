"""
generate_submission.py

Generates submission.jsonl — 30 canonical test outputs using the real LLM.
Requires LLM_PROVIDER and the matching API key set in your .env file.

Run: python generate_submission.py
"""

import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))

from bot import compose

# ── Reusable category contexts ───────────────────────────────────────────────

DENTIST = {
    "slug": "dentists",
    "voice": {"tone": "clinical-peer",
              "vocab_ok": ["fluoride","caries","recall","scaling"],
              "vocab_taboo": ["cure","guaranteed","permanent"]},
    "peer_stats": {"avg_ctr": 3.0, "avg_calls": 25, "avg_views": 600, "avg_rating": 4.3},
    "offer_catalog": [{"title": "Dental Cleaning @ ₹299", "price": 299},
                      {"title": "Check-up @ ₹199", "price": 199}],
    "digest": [{"title": "JIDA Oct: 3-month fluoride recall cuts caries 38%",
                "source": "JIDA Oct 2026 p.14",
                "summary": "2,100-patient RCT. 3-month recall 38% lower caries recurrence."}],
}

SALON = {
    "slug": "salons",
    "voice": {"tone": "warm-friendly",
              "vocab_ok": ["glow","style","treatment"],
              "vocab_taboo": ["guaranteed results"]},
    "peer_stats": {"avg_ctr": 4.2, "avg_calls": 38, "avg_views": 850, "avg_rating": 4.5},
    "offer_catalog": [{"title": "Haircut @ ₹99", "price": 99},
                      {"title": "Hair Colour @ ₹599", "price": 599}],
    "digest": [{"title": "Sat 2-5pm is peak demand slot across Bangalore salons",
                "source": "magicpin data Jun 2026",
                "summary": "3.2x weekday booking rate on Saturday afternoons."}],
}

GYM = {
    "slug": "gyms",
    "voice": {"tone": "motivational-coaching",
              "vocab_ok": ["members","gains","retention"],
              "vocab_taboo": ["guaranteed weight loss"]},
    "peer_stats": {"avg_ctr": 3.8, "avg_calls": 29, "avg_views": 720, "avg_rating": 4.2},
    "offer_catalog": [{"title": "Monthly Membership @ ₹1499", "price": 1499},
                      {"title": "Trial Week @ ₹299", "price": 299}],
    "digest": [{"title": "Budget gyms at ₹999/mo entering tier-1 cities",
                "source": "magicpin market data Jun 2026",
                "summary": "Premium gyms with community + PT see 40% lower churn."}],
}

REST = {
    "slug": "restaurants",
    "voice": {"tone": "operational-direct", "vocab_ok": [], "vocab_taboo": []},
    "peer_stats": {"avg_ctr": 5.1, "avg_calls": 52, "avg_views": 1200, "avg_rating": 4.3},
    "offer_catalog": [{"title": "Lunch Thali @ ₹149", "price": 149},
                      {"title": "Family Pack @ ₹599", "price": 599}],
    "digest": [],
}

PHARMA = {
    "slug": "pharmacies",
    "voice": {"tone": "trust-precision", "vocab_ok": [], "vocab_taboo": ["cure","miracle"]},
    "peer_stats": {"avg_ctr": 2.8, "avg_calls": 35, "avg_views": 750, "avg_rating": 4.5},
    "offer_catalog": [{"title": "Free BP Check", "price": 0},
                      {"title": "Diabetes Screening @ ₹49", "price": 49}],
    "digest": [],
}

# ── Builder helpers ──────────────────────────────────────────────────────────

def M(mid, cat_slug, name, owner, locality, city, ctr, calls, delta, lapsed,
      offers=None, signals=None, rating=4.2, reviews=80):
    return {
        "merchant_id": mid, "category_slug": cat_slug,
        "identity": {"name": name, "owner_first_name": owner,
                     "locality": locality, "city": city, "languages": ["Hindi","English"]},
        "performance": {
            "ctr": ctr, "views": calls * 25, "calls": calls,
            "calls_delta_7d": delta, "views_delta_7d": delta * 0.7,
            "rating": rating, "review_count": reviews,
        },
        "offers": offers or [],
        "signals": signals or (["ctr_below_peer_median"] if ctr < 3.5 else []),
        "customer_aggregate": {
            "total": lapsed * 2, "active": lapsed, "lapsed": int(lapsed * 0.5),
            "recall_due": int(lapsed * 0.15),
        },
        "subscription": {"status": "active"},
    }

def T(tid, kind, urgency, payload, supp, mid=None, cid=None,
      scope="merchant", source="internal"):
    t = {"id": tid, "kind": kind, "scope": scope, "source": source,
         "urgency": urgency, "payload": payload, "suppression_key": supp}
    if mid: t["merchant_id"] = mid
    if cid: t["customer_id"] = cid
    return t

def C(cid, mid, name, lang, last_visit, services, state, slots):
    return {
        "customer_id": cid, "merchant_id": mid,
        "identity": {"name": name, "phone": "+91...", "language": lang},
        "relationship": {"last_visit": last_visit, "services_used": services, "visits_total": 3},
        "state": state,
        "preferences": {"preferred_slots": slots, "opt_in": True},
        "consent": {},
    }

# ── 30 test cases ────────────────────────────────────────────────────────────

CASES = [
    # ── DENTISTS ──────────────────────────────────────────────────────────────
    ("d01", DENTIST,
     M("m_d01","dentists","Dr. Meera Dental","Meera","Lajpat Nagar","Delhi",
       2.1,18,-0.12,132,
       [{"id":"o1","title":"Dental Cleaning @ ₹299","price":299,"status":"active"}],
       ["ctr_below_peer_median","stale_posts"]),
     T("t_d01","research_digest_release",2,{"digest_week":"2026-W26"},"research:dentists:W26",
       source="external"),
     None),

    ("d02", DENTIST,
     M("m_d02","dentists","SmileCare Dental","Rajiv","Sector 14","Gurgaon",1.8,12,-0.28,52),
     T("t_d02","perf_dip",4,{"metric":"calls","delta_pct":-28,"current":12,"prev":17},
       "perf_dip:calls:m_d02","m_d02"),
     None),

    ("d03", DENTIST,
     M("m_d03","dentists","Dr. Priya Clinic","Priya","Bandra","Mumbai",3.8,32,0.12,290,
       [{"id":"o1","title":"Dental Cleaning @ ₹299","status":"active"}]),
     T("t_d03","recall_due",3,{"last_visit":"2025-12-10","service":"cleaning"},
       "recall:m_d03:c_d03","m_d03","c_d03","customer"),
     C("c_d03","m_d03","Anita Shah","English","2025-12-10",
       ["Dental Cleaning"],"lapsed_soft",["weekday evening"])),

    ("d04", DENTIST,
     M("m_d04","dentists","City Smile Dental","Arun","Koramangala","Bangalore",2.5,19,0.05,89),
     T("t_d04","market_trend",3,{"trend":"aligner search +62%","locality":"Koramangala"},
       "trend:aligners:m_d04",source="external"),
     None),

    ("d05", DENTIST,
     M("m_d05","dentists","Perfect Smile Clinic","Deepa","Anna Nagar","Chennai",
       1.5,8,0.0,28,[],["dormant_with_vera","ctr_below_peer_median"]),
     T("t_d05","dormant_merchant",3,{"days_silent":18},"dormant:m_d05","m_d05"),
     None),

    ("d06", DENTIST,
     M("m_d06","dentists","BrightSmile Clinic","Kiran","Dwarka","Delhi",2.0,14,-0.20,52),
     T("t_d06","customer_lapsed_soft",3,{"lapsed_count":55},"lapse:m_d06","m_d06"),
     None),

    ("d07", DENTIST,
     M("m_d07","dentists","Sunshine Dental","Sunita","Rohini","Delhi",3.5,28,0.10,180),
     T("t_d07","perf_spike",2,{"metric":"views","delta_pct":32,"current":700,"prev":530},
       "spike:views:m_d07","m_d07"),
     None),

    ("d08", DENTIST,
     M("m_d08","dentists","JubileeSmile","Leela","Jubilee Hills","Hyderabad",
       1.9,11,-0.35,48,[],["ctr_below_peer_median"]),
     T("t_d08","ctr_below_median",4,{"ctr":1.9,"peer_median":3.0,"gap_pct":37},
       "ctr:m_d08","m_d08"),
     None),

    ("d09", DENTIST,
     M("m_d09","dentists","Nandita Dental","Nandita","Satellite","Ahmedabad",2.7,19,-0.05,89),
     T("t_d09","stale_posts",3,{"days_since_last_post":28},"stale:m_d09","m_d09"),
     None),

    ("d10", DENTIST,
     M("m_d10","dentists","Dr. Ravi Clinic","Ravi","Banjara Hills","Hyderabad",
       2.9,22,0.03,110),
     T("t_d10","review_theme_emerged",3,{"theme":"long wait time","count":6},
       "review:m_d10","m_d10"),
     None),

    # ── SALONS ────────────────────────────────────────────────────────────────
    ("s01", SALON,
     M("m_s01","salons","Glamour Touch Salon","Priya","Koramangala","Bangalore",
       3.8,31,-0.31,180,
       [{"id":"o1","title":"Haircut @ ₹99","price":99,"status":"active"}],
       ["weekend_bookings_dropped"]),
     T("t_s01","perf_dip",4,{"metric":"weekend_bookings","delta_pct":-31,"current":21,"prev":31},
       "perf_dip:weekend:m_s01","m_s01"),
     None),

    ("s02", SALON,
     M("m_s02","salons","Trendy Cuts","Meena","Indiranagar","Bangalore",4.9,45,0.22,320,
       [{"id":"o1","title":"Bridal Package @ ₹4999","status":"active"}]),
     T("t_s02","customer_lapsed_soft",3,{"lapsed_count":160},"lapse:m_s02","m_s02"),
     None),

    ("s03", SALON,
     M("m_s03","salons","Style Studio","Kavya","Whitefield","Bangalore",2.8,22,-0.08,110),
     T("t_s03","festival",4,{"festival":"Raksha Bandhan","days_away":12},
       "festival:rakshabandhan:m_s03",source="external"),
     None),

    ("s04", SALON,
     M("m_s04","salons","Ritu Style","Ritu","Gachibowli","Hyderabad",3.1,24,-0.15,90),
     T("t_s04","perf_dip",4,{"metric":"calls","delta_pct":-15,"current":24,"prev":28},
       "perf_dip:calls:m_s04","m_s04"),
     None),

    ("s05", SALON,
     M("m_s05","salons","Anjali Cuts","Anjali","Hauz Khas","Delhi",5.2,52,0.18,320),
     T("t_s05","milestone_reached",2,{"milestone":"200 reviews"},
       "milestone:m_s05","m_s05"),
     None),

    ("s06", SALON,
     M("m_s06","salons","Pooja Beauty","Pooja","Salt Lake","Kolkata",3.9,36,-0.09,180),
     T("t_s06","customer_lapsed_soft",3,{"lapsed_count":70},"lapse:m_s06","m_s06"),
     None),

    # ── GYMS ──────────────────────────────────────────────────────────────────
    ("g01", GYM,
     M("m_g01","gyms","FitZone Gym","Rahul","Andheri West","Mumbai",3.4,22,0.15,110,
       [{"id":"o1","title":"Monthly Membership @ ₹1499","price":1499,"status":"active"}],
       ["new_competitor_opened_nearby"]),
     T("t_g01","competitor_opened",4,{"distance_m":400,"price_point":999},
       "competitor:m_g01","m_g01",source="external"),
     None),

    ("g02", GYM,
     M("m_g02","gyms","PowerHouse Fitness","Sanjay","Powai","Mumbai",2.9,18,-0.22,72),
     T("t_g02","perf_dip",4,{"metric":"calls","delta_pct":-22,"current":18,"prev":23},
       "perf_dip:calls:m_g02","m_g02"),
     None),

    ("g03", GYM,
     M("m_g03","gyms","Vijay Fitness","Vijay","Sector 18","Noida",
       2.8,17,-0.30,60,[],["dormant_with_vera"]),
     T("t_g03","dormant_merchant",3,{"days_silent":21},"dormant:m_g03","m_g03"),
     None),

    ("g04", GYM,
     M("m_g04","gyms","Amit Gym","Amit","Malad","Mumbai",4.1,33,0.08,150),
     T("t_g04","research_digest_release",2,{"digest_week":"2026-W26"},
       "research:gyms:W26",source="external"),
     None),

    ("g05", GYM,
     M("m_g05","gyms","Deepak Fitness","Deepak","Baner","Pune",3.2,21,-0.18,90,
       [],["new_competitor_opened_nearby"]),
     T("t_g05","competitor_opened",4,{"distance_m":600,"price_point":999},
       "competitor:m_g05","m_g05",source="external"),
     None),

    ("g06", GYM,
     M("m_g06","gyms","Prakash Gym","Prakash","Yelahanka","Bangalore",3.6,25,-0.08,120),
     T("t_g06","customer_lapsed_soft",3,{"lapsed_count":42},"lapse:m_g06","m_g06"),
     None),

    # ── RESTAURANTS ───────────────────────────────────────────────────────────
    ("r01", REST,
     M("m_r01","restaurants","Spice Garden","Vikram","Connaught Place","Delhi",
       4.8,48,-0.18,390,
       [{"id":"o1","title":"Lunch Thali @ ₹149","price":149,"status":"active"}],
       ["lunch_footfall_dropped"]),
     T("t_r01","perf_dip",4,{"metric":"footfall","delta_pct":-18,"current":48,"prev":59},
       "perf_dip:footfall:m_r01","m_r01"),
     None),

    ("r02", REST,
     M("m_r02","restaurants","Biryani House","Imran","Banjara Hills","Hyderabad",
       5.8,62,0.25,650),
     T("t_r02","milestone_reached",2,{"milestone":"500 reviews"},
       "milestone:500:m_r02","m_r02"),
     None),

    ("r03", REST,
     M("m_r03","restaurants","Rajan Kitchen","Rajan","Andheri East","Mumbai",4.5,41,-0.22,380),
     T("t_r03","perf_dip",4,{"metric":"orders","delta_pct":-22,"current":41,"prev":53},
       "perf_dip:orders:m_r03","m_r03"),
     None),

    ("r04", REST,
     M("m_r04","restaurants","Preethi Diner","Preethi","HSR Layout","Bangalore",6.1,68,0.12,650),
     T("t_r04","festival",4,{"festival":"Onam","days_away":8},
       "festival:onam:m_r04",source="external"),
     None),

    ("r05", REST,
     M("m_r05","restaurants","Kavitha Kitchen","Kavitha","Jayanagar","Bangalore",5.5,55,0.05,650),
     T("t_r05","review_theme_emerged",3,{"theme":"slow service","count":8},
       "review:m_r05","m_r05"),
     None),

    # ── PHARMACIES ────────────────────────────────────────────────────────────
    ("p01", PHARMA,
     M("m_p01","pharmacies","MedPlus Jayanagar","Suresh","Jayanagar","Bangalore",
       2.4,38,-0.10,210,
       [{"id":"o1","title":"Free BP Check","price":0,"status":"active"}]),
     T("t_p01","market_trend",3,{"trend":"diabetes screening queries up 45%"},
       "trend:diabetes:m_p01",source="external"),
     None),

    ("p02", PHARMA,
     M("m_p02","pharmacies","Mohan Pharmacy","Mohan","Rajajinagar","Bangalore",2.1,28,-0.12,160),
     T("t_p02","perf_dip",4,{"metric":"calls","delta_pct":-12,"current":28,"prev":32},
       "perf_dip:calls:m_p02","m_p02"),
     None),

    ("p03", PHARMA,
     M("m_p03","pharmacies","Ramesh Medicals","Ramesh","Velachery","Chennai",3.1,42,0.15,220),
     T("t_p03","market_trend",3,{"trend":"monsoon illness queries +38%"},
       "trend:monsoon:m_p03",source="external"),
     None),
]

# ── Run all 30 ───────────────────────────────────────────────────────────────

outputs = []
errors  = []

import time as _time

for case_id, cat, merch, trig, cust in CASES:
    try:
        result = compose(category=cat, merchant=merch, trigger=trig, customer=cust)
        entry  = {
            "id": case_id,
            "input": {
                "category_slug": cat["slug"],
                "merchant_id":   merch["merchant_id"],
                "trigger_kind":  trig["kind"],
                "has_customer":  cust is not None,
            },
            "output": result,
        }
        outputs.append(entry)
        print(f"[{len(outputs):02d}/30] {case_id}: {result['body'][:80]}...")
        _time.sleep(5)   # 5s gap — Groq free tier allows ~30 req/min, this stays safe
    except Exception as e:
        errors.append((case_id, str(e)))
        print(f"[ERROR] {case_id}: {e}")

with open("submission.jsonl", "w", encoding="utf-8") as f:
    for entry in outputs:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

print(f"\n{'='*60}")
print(f"submission.jsonl written — {len(outputs)}/30 entries")
if errors:
    print(f"Errors: {errors}")
else:
    print("All 30 cases succeeded ✓")
print("="*60)
