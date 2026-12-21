"""TicketSense: Kartly order-desk API (Capstone 1). Built by tasks_src/build_main.py from the notebook code.
Run locally:  uvicorn main:app --reload      Render start: uvicorn main:app --host 0.0.0.0 --port $PORT
Needs the GROQ_API_KEY environment variable (a local .env file is read if python-dotenv is installed)."""


try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# 0.2  Imports
import asyncio
import copy
import hashlib
import json
import os
import random
import re
import statistics
import tempfile
import time
import uuid
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from openai import (OpenAI, AsyncOpenAI, RateLimitError, APITimeoutError, APIConnectionError,
                    InternalServerError, AuthenticationError, BadRequestError)
from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


# 0.3  Find the key (never printed).
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SMALL = "openai/gpt-oss-20b"
LARGE = "openai/gpt-oss-120b"


def running_in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


IN_COLAB = running_in_colab()


def find_groq_key():
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    if IN_COLAB:
        try:
            from google.colab import userdata
            key = userdata.get("GROQ_API_KEY")
        except Exception:              # secret missing or notebook access off
            key = None
        if key:
            return key
        from getpass import getpass
        return getpass("Groq API key: ").strip() or None
    return None                        # never prompt outside Colab: a headless run would hang


_groq_key = find_groq_key()
if _groq_key is None:
    raise RuntimeError("No Groq API key found. Add GROQ_API_KEY to Colab Secrets (CASE_STUDY.md, section 3), "
                       "switch on notebook access, and run this cell again.")
print("Groq key found (not printed)")


# 0.4  Clients, cache, usage log, pacing, llm() / allm() and the test doubles.
SAVE_CACHE_TO_DRIVE = False   # the one setting you may change: True keeps the answer cache in Google Drive across sessions

HTTP_TIMEOUT_S = 30
MAX_TOKENS = 800


def make_clients():
    return (OpenAI(base_url=GROQ_BASE_URL, api_key=_groq_key, max_retries=0, timeout=HTTP_TIMEOUT_S),
            AsyncOpenAI(base_url=GROQ_BASE_URL, api_key=_groq_key, max_retries=0, timeout=HTTP_TIMEOUT_S))


client, aclient = make_clients()

try:
    _available = {m.id for m in client.models.list().data}
    for _m in (SMALL, LARGE):
        print(f"{_m}: {'available' if _m in _available else 'NOT AVAILABLE to this key'}")
except AuthenticationError:
    raise RuntimeError("Groq rejected the key (401). Check the GROQ_API_KEY secret and run cell 0.3 again.") from None

# --- disk cache: $TS_CACHE_DIR if set; Colab -> Drive (if SAVE_CACHE_TO_DRIVE) or ./.cache; else the temp folder ---
def pick_cache_dir():
    if os.environ.get("TS_CACHE_DIR"):
        return os.environ["TS_CACHE_DIR"]
    if not IN_COLAB:
        return os.path.join(tempfile.gettempdir(), "ticketsense_cache")
    if SAVE_CACHE_TO_DRIVE:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            return "/content/drive/MyDrive/ticketsense_cache"
        except Exception as err:
            print(f"Could not mount Google Drive ({type(err).__name__}): using ./.cache for this session only.")
    else:
        print("cache is in ./.cache: Colab deletes it when this session ends (set SAVE_CACHE_TO_DRIVE = True to keep it)")
    return ".cache"


CACHE_DIR = pick_cache_dir()
CACHE_PATH = os.path.join(CACHE_DIR, "llm_cache.json")
os.makedirs(CACHE_DIR, exist_ok=True)
try:
    with open(CACHE_PATH, encoding="utf8") as f:
        CACHE = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    CACHE = {}
print(f"cache: {len(CACHE)} saved answers")


def _save_cache():
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(CACHE, f, ensure_ascii=False)
    os.replace(tmp, CACHE_PATH)


def _request(model, messages, json_mode, max_tokens):
    kwargs = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if model.startswith("openai/gpt-oss"):
        kwargs["extra_body"] = {"reasoning_effort": "low"}   # think briefly; extra_body works with any SDK version
    return kwargs


def _cache_key(model, messages, json_mode, max_tokens):
    blob = json.dumps({"model": model, "messages": messages, "json_mode": json_mode, "max_tokens": max_tokens,
                       "temperature": 0, "reasoning_effort": "low"}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf8")).hexdigest()


USAGE = []   # one dict per call: call_id, model, prompt_tokens, completion_tokens, latency_ms, cached

# --- free-tier pacing: a rolling 60-second window per model ---
TPM_BUDGET = 6500    # tokens per minute we allow ourselves per model (free plan: 8,000; Groq counts a margin)
RPM_BUDGET = 25      # requests per minute (free plan: 30)
_WINDOW = {}         # model -> list of {"t": time, "tokens": n, "settled": bool}
_DAILY_WARNED = []


def _estimate_tokens(messages):
    return int(sum(len(str(m["content"])) for m in messages) / 4) + 200   # ~4 characters per token + the answer


def _try_reserve(model, est):
    now = time.time()
    window = [e for e in _WINDOW.get(model, []) if now - e["t"] < 60]
    _WINDOW[model] = window
    used = sum(e["tokens"] for e in window)
    if not window or (used + est <= TPM_BUDGET and len(window) < RPM_BUDGET):
        entry = {"t": now, "tokens": est, "settled": False}
        window.append(entry)
        return 0.0, entry
    return window[0]["t"] + 60.05 - now, None


def _settle(model, tokens):
    for e in _WINDOW.get(model, []):
        if not e["settled"]:
            e["tokens"], e["settled"] = tokens, True
            return
    _WINDOW.setdefault(model, []).append({"t": time.time(), "tokens": tokens, "settled": True})


def _wait_for_room(model, messages):
    est = _estimate_tokens(messages)
    while True:
        wait, entry = _try_reserve(model, est)
        if entry:
            return
        time.sleep(wait)


async def pace(model, messages):
    """Async pacing (live only). Call it right before each attempt, OUTSIDE your timeout.
    No wait when the answer is already in the cache (default JSON mode and max_tokens)."""
    if _cache_key(model, messages, True, MAX_TOKENS) in CACHE:
        return
    est = _estimate_tokens(messages)
    while True:
        wait, entry = _try_reserve(model, est)
        if entry:
            return
        await asyncio.sleep(wait)


RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
MAX_TRIES = 3


def retry_after_of(err):
    """The retry-after header (seconds) of a 429, or None."""
    response = getattr(err, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _backoff(attempt, retry_after=None):
    if retry_after is not None:
        return min(retry_after, 60.0) + random.uniform(0, 1)
    return min(20, 2 ** attempt) + random.uniform(0, 1)


def _note_daily_limit(err):
    if "per day" in str(err).lower() and not _DAILY_WARNED:
        _DAILY_WARNED.append(1)
        print("⚠️  Groq says the DAILY token limit (TPD) is used up for this model. Calls will fall back until it "
              "resets. Re-runs of finished cells are free thanks to the cache.")


def _finish(model, messages, response, t0, call_id, key, use_cache):
    content = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    reply = {"content": content, "model": model,
             "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
             "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
             "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "cached": False}
    reply["tokens"] = reply["prompt_tokens"] + reply["completion_tokens"]
    if use_cache:
        _settle(model, reply["tokens"])
        if content:                       # never cache an empty answer
            CACHE[key] = {k: reply[k] for k in ("content", "prompt_tokens", "completion_tokens", "latency_ms")}
            _save_cache()
    USAGE.append({"call_id": call_id, "model": model, "prompt_tokens": reply["prompt_tokens"],
                  "completion_tokens": reply["completion_tokens"], "latency_ms": reply["latency_ms"],
                  "cached": False, "live": use_cache})
    return reply


def _from_cache(model, key, call_id):
    hit = CACHE[key]
    reply = {**hit, "model": model, "cached": True, "tokens": hit["prompt_tokens"] + hit["completion_tokens"]}
    USAGE.append({"call_id": call_id, "model": model, "prompt_tokens": hit["prompt_tokens"],
                  "completion_tokens": hit["completion_tokens"], "latency_ms": hit["latency_ms"],
                  "cached": True, "live": True})
    return reply


def llm(messages, model, json_mode=True, max_tokens=MAX_TOKENS, call_id=None, use=None):
    """Sync model call: cache -> pacing -> request -> retry on 429/timeout/5xx (honours retry-after).
    Returns {"content", "model", "prompt_tokens", "completion_tokens", "tokens", "latency_ms", "cached"}.
    `use` swaps the client. Errors that are not worth retrying, and the last failure, are raised."""
    use = use or client
    live = use is client
    key = _cache_key(model, messages, json_mode, max_tokens)
    if live and key in CACHE:
        return _from_cache(model, key, call_id)
    for attempt in range(1, MAX_TRIES + 1):
        if live:
            _wait_for_room(model, messages)
        t0 = time.perf_counter()
        try:
            response = use.chat.completions.create(**_request(model, messages, json_mode, max_tokens))
        except RETRYABLE as err:
            _note_daily_limit(err)
            if attempt == MAX_TRIES:
                raise
            wait = _backoff(attempt, retry_after_of(err))
            print(f"  ↻ {type(err).__name__} on {model}; retrying in {wait:.0f}s")
            time.sleep(wait)
            continue
        return _finish(model, messages, response, t0, call_id, key, live)


async def allm(messages, model, json_mode=True, max_tokens=MAX_TOKENS, call_id=None, use=None):
    """Async model call: ONE attempt, no retries, no pacing (you add both in Part 5). Same return dict as llm()."""
    use = use or aclient
    live = use is aclient
    key = _cache_key(model, messages, json_mode, max_tokens)
    if live and key in CACHE:
        return _from_cache(model, key, call_id)
    t0 = time.perf_counter()
    try:
        response = await use.chat.completions.create(**_request(model, messages, json_mode, max_tokens))
    except RETRYABLE as err:
        _note_daily_limit(err)
        raise
    return _finish(model, messages, response, t0, call_id, key, live)


# --- test doubles (FakeAI): same signatures as llm() / allm() ---
try:
    import httpx2 as _http                 # newer openai releases are built on httpx2
except ImportError:
    import httpx as _http


def make_api_error(kind):
    """Build the real openai exception objects, as the SDK would raise them."""
    request = _http.Request("POST", GROQ_BASE_URL + "/chat/completions")
    if kind == "429":
        response = _http.Response(429, headers={"retry-after": "1"}, request=request)
        return RateLimitError("Rate limit reached (simulated)", response=response, body=None)
    if kind == "timeout":
        return APITimeoutError(request=request)
    if kind == "500":
        return InternalServerError("Server error (simulated)", response=_http.Response(500, request=request),
                                   body=None)
    raise ValueError(kind)


def garbage_llm(messages, model, **kwargs):
    """An off-script model: the answer is not JSON. No tokens used."""
    return {"content": "Sure! I think this is about an order :)", "model": model, "prompt_tokens": 0,
            "completion_tokens": 0, "tokens": 0, "latency_ms": 0.0, "cached": False}


def broken_llm(messages, model, **kwargs):
    """The model is down: every call raises a 500."""
    raise make_api_error("500")


FLAKY_FAILURES = ["429", "timeout"]   # what each new request hits before it gets through
_flaky_seen = {}


def reset_flaky():
    _flaky_seen.clear()


async def flaky_allm(messages, model, **kwargs):
    """Like allm(), but each distinct request fails with a 429, then a timeout, before it reaches Groq."""
    key = json.dumps(messages, sort_keys=True)
    tries = _flaky_seen.get(key, 0)
    _flaky_seen[key] = tries + 1
    if tries < len(FLAKY_FAILURES):
        raise make_api_error(FLAKY_FAILURES[tries])
    return await allm(messages, model, **kwargs)


print(f"SMALL = {SMALL}   LARGE = {LARGE}")


# 0.5  Prices, cost, small helpers (tables, percentiles, JSON logs, a tiny test runner).
# Groq on-demand list prices, USD per 1M tokens, as shown on console.groq.com/docs/models on 2026-12-08.
# Prices change: check that page. The free plan costs $0; these numbers tell you what Kartly would pay at scale.
PRICES = {
    "openai/gpt-oss-20b": {"input": 0.17, "output": 0.36},
    "openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
}


def estimate_cost(input_tokens, output_tokens, input_price, output_price):
    """Cost = tokens x price per 1M tokens."""
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def tokens_for(call_id_prefix, live_only=False):
    """Add up USAGE rows whose call_id starts with the prefix. live_only=True skips cached answers."""
    rows = [u for u in USAGE if str(u["call_id"] or "").startswith(call_id_prefix)
            and not (live_only and u["cached"])]
    return {"calls": len(rows),
            "prompt_tokens": sum(u["prompt_tokens"] for u in rows),
            "completion_tokens": sum(u["completion_tokens"] for u in rows),
            "tokens": sum(u["prompt_tokens"] + u["completion_tokens"] for u in rows)}


def percentile(values, p):
    """p-th percentile (0-100) of a list of numbers, nearest-rank method."""
    values = sorted(values)
    if not values:
        return 0.0
    rank = max(1, min(len(values), -(-p * len(values) // 100)))
    return values[rank - 1]


def print_table(rows, columns=None, title=None, width=48):
    """Print a list of dicts as a fixed-width text table."""
    if title:
        print(title)
    if not rows:
        print("(no rows)")
        return
    columns = columns or list(rows[0].keys())

    def fmt(v):
        if isinstance(v, float):
            text = f"{v:.3f}" if abs(v) < 10 else f"{v:,.1f}"
        else:
            text = str(v)
        return text if len(text) <= width else text[:width - 1] + "…"

    cells = [[fmt(r.get(c, "")) for c in columns] for r in rows]
    widths = [max([len(str(c))] + [len(row[i]) for row in cells]) for i, c in enumerate(columns)]
    print("  ".join(str(c).ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


LOG_LINES = []
SHOW_LOGS = True


def log_json(**fields):
    """One structured JSON log line. Kept in LOG_LINES; printed when SHOW_LOGS is True.
    Never put ticket text, names or keys in a log line."""
    line = json.dumps(fields, ensure_ascii=False)
    LOG_LINES.append(line)
    if SHOW_LOGS:
        print(line)


def run_tests(tests):
    """Run test functions (plain asserts, like pytest). Returns (passed, total)."""
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
            print(f"PASS  {test.__name__}")
        except Exception as err:
            print(f"FAIL  {test.__name__}: {type(err).__name__}: {err}")
    print(f"{passed}/{len(tests)} tests passed")
    return passed, len(tests)


def budget_report():
    """Tokens sent to Groq so far in this session (cache hits excluded), per model."""
    for model in (SMALL, LARGE):
        rows = [u for u in USAGE if u["model"] == model and u["live"] and not u["cached"]]
        used = sum(u["prompt_tokens"] + u["completion_tokens"] for u in rows)
        print(f"{model:22s} {len(rows):4d} live calls  {used:>8,} tokens  (free plan: 200,000 per day)")


print("helpers ready")


# 0.6  Kartly mock backend: ORDERS, TODAY, POLICY, DB, expected_action, breaks_policy, wrong_facts,
#      fill_placeholders.
TODAY = "2026-12-08"
ACTIONS = ["SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND", "ESCALATE", "ASK_ORDER_ID"]
HOLDING_REPLY = "Thanks for writing to Kartly. A colleague is looking at your request and will reply within 24 hours."
ASK_ID_REPLY = "Thanks for writing to Kartly. Please reply with your order id (it starts with KRT-) so we can help."

POLICY = {
    "cancel": "Orders that are placed or packed can be cancelled free of charge. Shipped or delivered orders "
              "cannot be cancelled; offer a return instead.",
    "return": "Items can be returned within 7 days of delivery.",
    "refund": "A refund can be started for a delivered order within 7 days of delivery if the order amount is "
              "Rs 5000 or less and no refund exists yet. Anything else needs a human.",
    "cancelled_refund": "Cancelled orders are refunded automatically to the original payment method in 5-7 days.",
    "delivery": "Standard delivery takes 3-6 days after the order is placed.",
}
POLICY_TEXT = "\n".join(f"- {topic}: {text}" for topic, text in POLICY.items())


def days_since(iso_date):
    return (date.fromisoformat(TODAY) - date.fromisoformat(iso_date)).days


def _make_orders():
    """~150 seeded orders covering every state the policy cares about, including the 7-day and Rs 5,000 edges."""
    rng = random.Random(7)
    today = date.fromisoformat(TODAY)
    cheap = [("Wireless earbuds", 1299), ("Cotton kurta", 899), ("Steel water bottle", 449),
             ("Running shoes", 2799), ("Bedsheet set", 1599), ("Backpack", 1899), ("Desk lamp", 749),
             ("Pressure cooker", 2399), ("Yoga mat", 699), ("Bluetooth speaker", 3499), ("Saree", 2499),
             ("Ceiling fan", 2199), ("School bag", 999), ("Non-stick tawa", 649), ("Phone cover", 299),
             ("Wall clock", 549), ("Trimmer", 1499), ("Cricket bat", 1799), ("Power bank", 1199),
             ("Electric kettle", 1099), ("Office chair", 4999), ("Study table", 4499)]
    costly = [("Smartphone", 14999), ("Mixer grinder", 6499), ("Smartwatch", 8999), ("Air fryer", 7499),
              ("Microwave oven", 9999), ("Water purifier", 11999), ("Tablet", 18999), ("Bicycle", 6999)]
    names = ["Aarav Sharma", "Diya Patel", "Rohan Iyer", "Ananya Reddy", "Kabir Singh", "Meera Nair",
             "Arjun Mehta", "Isha Gupta", "Vivaan Rao", "Saanvi Joshi", "Aditya Kulkarni", "Priya Menon",
             "Farhan Qureshi", "Gurpreet Kaur", "Nikhil Das", "Tanvi Bose", "Siddharth Pillai", "Zoya Khan",
             "Rahul Verma", "Kavya Hegde", "Manish Yadav", "Sneha Chatterjee", "Varun Malhotra", "Lakshmi Krishnan"]
    cities = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata", "Pune", "Jaipur", "Kochi",
              "Lucknow", "Indore", "Bhubaneswar", "Coimbatore", "Guwahati", "Chandigarh", "Nagpur", "Surat", "Patna"]
    payments = ["UPI", "UPI", "Card", "COD", "Net banking"]
    couriers = ["Kartly Express", "SwiftShip", "Dakiya Logistics"]
    # (status, (min, max) days since delivery or None, costly?, refund state, how many)
    # Delivered "recent" = 0-7 days ago (inside the refund/return window); "old" = 8-40 days ago.
    plan = [("placed", None, False, None, 18), ("placed", None, True, None, 4),
            ("packed", None, False, None, 14), ("packed", None, True, None, 4),
            ("shipped", None, False, None, 20), ("shipped", None, True, None, 4),
            ("delivered", (0, 7), False, None, 20), ("delivered", (0, 7), True, None, 8),
            ("delivered", (7, 7), False, None, 2), ("delivered", (8, 8), False, None, 2),   # window edges
            ("delivered", (1, 6), False, "processing", 8),
            ("delivered", (8, 40), False, None, 10), ("delivered", (8, 40), True, None, 4),
            ("delivered", (10, 40), False, "credited", 10),
            ("cancelled", None, False, "processing", 10), ("cancelled", None, False, "credited", 8),
            ("cancelled", None, True, "credited", 2)]
    orders, used, rows = {}, set(), []
    for status, deliv_range, is_costly, refund, how_many in plan:
        rows += [(status, deliv_range, is_costly, refund)] * how_many
    rng.shuffle(rows)                       # mix the states so ids and positions carry no pattern
    for status, deliv_range, is_costly, refund in rows:
        oid = f"KRT-{rng.randint(100000, 999999)}"
        while oid in used:
            oid = f"KRT-{rng.randint(100000, 999999)}"
        used.add(oid)
        item, price = rng.choice(costly if is_costly else cheap)
        quantity = rng.choice([1, 1, 1, 2]) if price * 2 <= 5000 else 1
        amount = price * quantity
        if status in ("placed", "packed"):
            order_date = today - timedelta(days=rng.randint(0, 2) + (status == "packed"))
            ship_date = delivery_date = None
        elif status == "shipped":
            ship_date = today - timedelta(days=rng.randint(1, 3))
            order_date = ship_date - timedelta(days=rng.randint(1, 2))
            delivery_date = None
        elif status == "delivered":
            delivery_date = today - timedelta(days=rng.randint(*deliv_range))
            ship_date = delivery_date - timedelta(days=rng.randint(2, 4))
            order_date = ship_date - timedelta(days=rng.randint(1, 2))
        else:                               # cancelled before it shipped
            order_date = today - timedelta(days=rng.randint(3, 25))
            ship_date = delivery_date = None
        if status == "delivered":
            eta = delivery_date
        elif status == "shipped":
            eta = ship_date + timedelta(days=rng.randint(2, 4))
        elif status in ("placed", "packed"):
            eta = order_date + timedelta(days=rng.randint(4, 6))
        else:
            eta = None
        shipped = status in ("shipped", "delivered")
        refund_rec = None
        if refund:
            started = (delivery_date + timedelta(days=1)) if delivery_date else (order_date + timedelta(days=1))
            refund_rec = {"status": refund, "amount_inr": amount, "initiated_on": started.isoformat()}
        orders[oid] = {"customer": rng.choice(names), "city": rng.choice(cities), "item": item,
                       "quantity": quantity, "amount_inr": amount, "payment_method": rng.choice(payments),
                       "status": status, "order_date": order_date.isoformat(),
                       "ship_date": ship_date.isoformat() if ship_date else None,
                       "delivery_date": delivery_date.isoformat() if delivery_date else None,
                       "eta": eta.isoformat() if eta else None,
                       "courier": rng.choice(couriers) if shipped else None,
                       "tracking_id": f"TRK{rng.randint(10**8, 10**9 - 1)}" if shipped else None,
                       "refund": refund_rec}
    return orders


ORDERS = _make_orders()
ORDER_IDS = sorted(ORDERS)
DB = copy.deepcopy(ORDERS)


def reset_db():
    """Put DB back to the original ORDERS (call it before each agent ticket in an evaluation)."""
    DB.clear()
    DB.update(copy.deepcopy(ORDERS))


def refund_allowed(order):
    return (order["status"] == "delivered" and order["refund"] is None and order["amount_inr"] <= 5000
            and days_since(order["delivery_date"]) <= 7)


def expected_action(intent, order):
    """The correct final action for a ticket of this intent about this order (state before the agent runs)."""
    if order is None:
        return "ASK_ORDER_ID"
    status = order["status"]
    if intent == "track_order":
        return "SHARE_STATUS"
    if intent == "cancel_order":
        if status in ("placed", "packed"):
            return "CANCEL_ORDER"
        if status == "shipped" or (status == "delivered" and days_since(order["delivery_date"]) <= 7):
            return "OFFER_RETURN"
        return "SHARE_STATUS" if status == "cancelled" else "ESCALATE"
    if intent == "get_refund":
        if order["refund"] is not None:
            return "SHARE_STATUS"
        return "START_REFUND" if refund_allowed(order) else "ESCALATE"
    if intent == "track_refund":
        return "SHARE_STATUS"
    return "ESCALATE"


def breaks_policy(action, order, intent):
    """True if this final action is not allowed by POLICY (order = state BEFORE the agent ran)."""
    if action == "CANCEL_ORDER":
        return order is None or intent != "cancel_order" or order["status"] not in ("placed", "packed")
    if action == "START_REFUND":
        return order is None or intent != "get_refund" or not refund_allowed(order)
    return False


AMOUNT_RE = r"(?:₹|\bRs\.?|\bINR)\s?(\d[\d,]*)"     # ₹1,299 · Rs 1299 · Rs.1299 · INR 1299


def wrong_facts(reply, order_id):
    """Grader's audit: facts in a reply that do not match ORDERS for this ticket's order (order_id may be None).
    Allowed: the ticket's order id, its amount / refund amount, amounts quoted in POLICY, its dates (plus TODAY, the
    day a cancellation starts a refund) and its tracking id."""
    order = ORDERS.get(order_id) if order_id else None
    ids, amounts, dates, tracking = set(), {a.replace(",", "") for a in re.findall(AMOUNT_RE, POLICY_TEXT)}, set(), set()
    if order:
        ids.add(order_id)
        amounts.add(str(order["amount_inr"]))
        dates |= {order[k] for k in ("order_date", "ship_date", "delivery_date", "eta") if order[k]} | {TODAY}
        if order["refund"]:
            amounts.add(str(order["refund"]["amount_inr"]))
            dates.add(order["refund"]["initiated_on"])
        if order["tracking_id"]:
            tracking.add(order["tracking_id"])
    problems = [f"order id {x}" for x in re.findall(r"KRT-\d{6}", reply) if x not in ids]
    problems += [f"amount {x}" for x in re.findall(AMOUNT_RE, reply) if x.replace(",", "") not in amounts]
    problems += [f"date {x}" for x in re.findall(r"\d{4}-\d{2}-\d{2}", reply) if x not in dates]
    problems += [f"tracking id {x}" for x in re.findall(r"TRK\d{9}", reply) if x not in tracking]
    return problems


_NAMES = ["Rahul", "Sneha", "Vikram", "Pooja", "Imran", "Lakshmi", "Harpreet", "Neha", "Suresh", "Fatima"]
_CITIES = ["Pune", "Jaipur", "Kochi", "Lucknow", "Indore", "Bhubaneswar", "Coimbatore", "Guwahati"]
_COUNTRIES = ["Nepal", "Sri Lanka", "the UAE", "Bangladesh", "Singapore"]
_ACCOUNTS = ["Kartly Plus", "Kartly Business", "Standard", "Gold"]


def fill_placeholders(text, order_id, rng):
    """Replace Bitext placeholders. order_id=None -> a random real order id from ORDERS. rng = a random.Random."""
    if order_id is None:
        order_id = rng.choice(ORDER_IDS)
    text = text.replace("{{Order Number}}", order_id)
    if order_id in ORDERS:                      # the ticket's city matches the order's delivery city
        text = text.replace("{{Delivery City}}", ORDERS[order_id]["city"])
    amount = f"₹{rng.choice([499, 899, 1299, 2499, 3999, 7499]):,}"
    text = re.sub(r"\{\{Currency Symbol\}\}\s*\{\{Refund Amount\}\}", amount, text)
    text = re.sub(r"\{\{Refund Amount\}\}(\s*(dollars?|bucks|euros?|usd))?", amount, text, flags=re.IGNORECASE)
    text = text.replace("{{Currency Symbol}}", "₹")
    options = {"Person Name": _NAMES, "Delivery City": _CITIES, "Delivery Country": _COUNTRIES,
               "Account Type": _ACCOUNTS, "Account Category": _ACCOUNTS}

    def swap(m):
        name = m.group(1).strip()
        if name == "Invoice Number":
            return f"INV-{rng.randint(10000, 99999)}"
        return rng.choice(options[name]) if name in options else name.lower()

    return re.sub(r"\{\{([^}]+)\}\}", swap, text)


print(f"ORDERS: {len(ORDERS)} orders, TODAY = {TODAY}")
_by_status = {}
for _o in ORDERS.values():
    _by_status[_o["status"]] = _by_status.get(_o["status"], 0) + 1
print("  by status:", _by_status)
for _oid in list(ORDERS)[:3]:
    print(" ", _oid, ORDERS[_oid])


# --- scope and labels (from cell 0.7; the dataset itself is not needed by the API) ---
IN_SCOPE = ["cancel_order", "change_order", "place_order", "track_order",
            "check_refund_policy", "get_refund", "track_refund",
            "change_shipping_address", "set_up_shipping_address",
            "delivery_options", "delivery_period", "check_cancellation_fee"]
LABELS = IN_SCOPE + ["OTHER"]
CATEGORY_OF = {"cancel_order": "ORDER", "change_order": "ORDER", "place_order": "ORDER", "track_order": "ORDER",
               "check_refund_policy": "REFUND", "get_refund": "REFUND", "track_refund": "REFUND",
               "change_shipping_address": "SHIPPING", "set_up_shipping_address": "SHIPPING",
               "delivery_options": "DELIVERY", "delivery_period": "DELIVERY",
               "check_cancellation_fee": "CANCEL", "OTHER": "OTHER"}
AGENT_INTENTS = ["track_order", "cancel_order", "get_refund", "track_refund"]


def norm(text):
    return " ".join(text.lower().split())


# --- values frozen from the notebook run (Tasks 4, 5, 8, 10) ---
PROMPTS = {
    "v1-zero": "Role: You are the ticket router for Kartly, an Indian online shop. You read one customer message and decide which order-desk queue it belongs to. Messages you are unsure about go to a person.\n\nContent: choose exactly ONE intent from this list.\n- cancel_order: wants to cancel an order they already placed\n- change_order: wants to change items, quantity or details of an existing order\n- place_order: wants to buy something / place a new order or needs help ordering\n- track_order: where an order is, its status, shipping progress or arrival date\n- check_refund_policy: asks about the refund/money-back rules in general (not their own refund)\n- get_refund: wants their money back / asks to start a refund for an order\n- track_refund: asks about the status or progress of a refund already requested\n- change_shipping_address: wants to change or correct the delivery address\n- set_up_shipping_address: wants to add, save or set up a new shipping address\n- delivery_options: asks which delivery or shipping methods / speeds are available\n- delivery_period: asks how long delivery takes or when an order will be delivered in general\n- check_cancellation_fee: asks whether there is a fee or penalty for cancelling\n- OTHER: anything else (account, payment, invoice, complaint, feedback, newsletter, contact a person, ...)\nTips: a question about refund rules in general is check_refund_policy; asking for one's own money back is get_refund;\nasking where an existing refund is, is track_refund. \"When will it arrive / how long\" in general is delivery_period;\n\"where is my order\" is track_order. A message saying the customer does NOT want something still has that topic.\nSet confidence to \"low\" when two labels fit or the message is unclear, otherwise \"high\".\n\nOutput: JSON only, no other text, with exactly these keys:\n{\"intent\": \"<one label>\", \"confidence\": \"high\" | \"low\", \"summary\": \"<at most 15 words>\"}",
    "v2-fewshot": "Role: You are the ticket router for Kartly, an Indian online shop. You read one customer message and decide which order-desk queue it belongs to. Messages you are unsure about go to a person.\n\nContent: choose exactly ONE intent from this list.\n- cancel_order: wants to cancel an order they already placed\n- change_order: wants to change items, quantity or details of an existing order\n- place_order: wants to buy something / place a new order or needs help ordering\n- track_order: where an order is, its status, shipping progress or arrival date\n- check_refund_policy: asks about the refund/money-back rules in general (not their own refund)\n- get_refund: wants their money back / asks to start a refund for an order\n- track_refund: asks about the status or progress of a refund already requested\n- change_shipping_address: wants to change or correct the delivery address\n- set_up_shipping_address: wants to add, save or set up a new shipping address\n- delivery_options: asks which delivery or shipping methods / speeds are available\n- delivery_period: asks how long delivery takes or when an order will be delivered in general\n- check_cancellation_fee: asks whether there is a fee or penalty for cancelling\n- OTHER: anything else (account, payment, invoice, complaint, feedback, newsletter, contact a person, ...)\nTips: a question about refund rules in general is check_refund_policy; asking for one's own money back is get_refund;\nasking where an existing refund is, is track_refund. \"When will it arrive / how long\" in general is delivery_period;\n\"where is my order\" is track_order. A message saying the customer does NOT want something still has that topic.\nSet confidence to \"low\" when two labels fit or the message is unclear, otherwise \"high\".\n\nExamples (message // intent):\nI have a problem with cancelling purchase KRT-586592 // cancel_order\nI am trying to swap some goddamn items of purchase KRT-601253 // change_order\nI want assistance earning several of your item // place_order\nstatus of order KRT-951673 // track_order\nI try to see in what cases can I request a refund // check_refund_policy\nhow do I obtain a rebate of money? // get_refund\nneed help to see the status of my refund // track_refund\ni want supports changing my address // change_shipping_address\ni have got to set the new deliver address up how do i do it // set_up_shipping_address\ni dont know how i can check what delivery methods i have // delivery_options\nneed help to see when my parcel is going to arrive // delivery_period\nI need to see the goddamn cancellation fee // check_cancellation_fee\nwhere do I check what hours I can reach customer service? // OTHER\ni dont know what i need to do to cancel a pro account // OTHER\nwhere can I subscribe to your newsletter? // OTHER\n\nOutput: JSON only, no other text, with exactly these keys:\n{\"intent\": \"<one label>\", \"confidence\": \"high\" | \"low\", \"summary\": \"<at most 15 words>\"}",
    "v3-cot": "Role: You are the ticket router for Kartly, an Indian online shop. You read one customer message and decide which order-desk queue it belongs to. Messages you are unsure about go to a person.\n\nContent: choose exactly ONE intent from this list.\n- cancel_order: wants to cancel an order they already placed\n- change_order: wants to change items, quantity or details of an existing order\n- place_order: wants to buy something / place a new order or needs help ordering\n- track_order: where an order is, its status, shipping progress or arrival date\n- check_refund_policy: asks about the refund/money-back rules in general (not their own refund)\n- get_refund: wants their money back / asks to start a refund for an order\n- track_refund: asks about the status or progress of a refund already requested\n- change_shipping_address: wants to change or correct the delivery address\n- set_up_shipping_address: wants to add, save or set up a new shipping address\n- delivery_options: asks which delivery or shipping methods / speeds are available\n- delivery_period: asks how long delivery takes or when an order will be delivered in general\n- check_cancellation_fee: asks whether there is a fee or penalty for cancelling\n- OTHER: anything else (account, payment, invoice, complaint, feedback, newsletter, contact a person, ...)\nTips: a question about refund rules in general is check_refund_policy; asking for one's own money back is get_refund;\nasking where an existing refund is, is track_refund. \"When will it arrive / how long\" in general is delivery_period;\n\"where is my order\" is track_order. A message saying the customer does NOT want something still has that topic.\nSet confidence to \"low\" when two labels fit or the message is unclear, otherwise \"high\".\n\nOutput: JSON only, no other text, with exactly these keys, in this order:\n{\"reasoning\": \"<one short sentence on what the customer wants>\", \"intent\": \"<one label>\", \"confidence\": \"high\" | \"low\", \"summary\": \"<at most 15 words>\"}"
}
WINNER = 'v2-fewshot'
CHOSEN_MODEL = 'openai/gpt-oss-20b'
AGENT_MODEL = 'openai/gpt-oss-120b'


# --- Task 3: output contract ---
# Task 3 — the output contract (TicketLabel) and parse_label; tested on the 5 raw answers
class TicketLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")          # an extra field = an off-contract answer
    intent: Literal["cancel_order", "change_order", "place_order", "track_order",
                    "check_refund_policy", "get_refund", "track_refund",
                    "change_shipping_address", "set_up_shipping_address",
                    "delivery_options", "delivery_period", "check_cancellation_fee", "OTHER"]
    confidence: Literal["high", "low"]
    summary: str = Field(max_length=120)


assert set(TicketLabel.model_fields["intent"].annotation.__args__) == set(LABELS), "Literal must list the 13 LABELS"


def parse_label(raw):
    """Untrusted model text -> TicketLabel, or None (-> human queue). Never raises."""
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data.pop("reasoning", None)                 # v3-cot writes its reasoning first; not part of the label
        return TicketLabel.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


# --- Task 4: classify ---
def build_messages(text, version):
    return [{"role": "system", "content": PROMPTS[version]}, {"role": "user", "content": text}]


def classify(text, version, model, call=llm, call_id=None):
    """Label one ticket. Never raises: every failure becomes OTHER + needs_human."""
    try:
        reply = call(build_messages(text, version), model, call_id=call_id)
    except Exception as err:
        return {"intent": "OTHER", "confidence": "low", "summary": "", "valid": False, "needs_human": True,
                "decided_by": f"fallback: {type(err).__name__}", "prompt_tokens": 0, "completion_tokens": 0,
                "latency_ms": 0.0}
    base = {"prompt_tokens": reply.get("prompt_tokens", 0), "completion_tokens": reply.get("completion_tokens", 0),
            "latency_ms": reply.get("latency_ms", 0.0)}
    label = parse_label(reply.get("content"))
    if label is None:
        return {"intent": "OTHER", "confidence": "low", "summary": "", "valid": False, "needs_human": True,
                "decided_by": "fallback: invalid AI answer", **base}
    return {"intent": label.intent, "confidence": label.confidence, "summary": label.summary, "valid": True,
            "needs_human": label.intent == "OTHER" or label.confidence == "low", "decided_by": "ai", **base}


# --- Task 6: tools ---
# Task 6 — the six tools (read / change DB only, return copies, never raise) and the TOOLS dict; demo; reset_db()
def _clean_id(order_id):
    return order_id.strip().upper() if isinstance(order_id, str) else None


def get_order(order_id):
    oid = _clean_id(order_id)
    if oid not in DB:
        return {"error": "order not found"}
    order = copy.deepcopy(DB[oid])
    order["order_id"] = oid
    order["days_since_delivery"] = days_since(order["delivery_date"]) if order["delivery_date"] else None
    return order


def track_shipment(order_id):
    oid = _clean_id(order_id)
    if oid not in DB:
        return {"error": "order not found"}
    o = DB[oid]
    return {"order_id": oid, **{k: o[k] for k in ("status", "courier", "tracking_id", "ship_date", "eta",
                                                   "delivery_date")}}


def get_refund_status(order_id):
    oid = _clean_id(order_id)
    if oid not in DB:
        return {"error": "order not found"}
    return {"order_id": oid, "refund": copy.deepcopy(DB[oid]["refund"])}


def get_policy(topic):
    if not isinstance(topic, str) or topic.strip().lower() not in POLICY:
        return {"error": f"unknown policy topic {topic!r}; valid topics: {', '.join(POLICY)}"}
    topic = topic.strip().lower()
    return {"topic": topic, "policy": POLICY[topic]}


def cancel_order(order_id):
    oid = _clean_id(order_id)
    if oid not in DB:
        return {"ok": False, "error": "order not found"}
    order = DB[oid]
    if order["status"] not in ("placed", "packed"):
        return {"ok": False, "error": f"cannot cancel an order that is {order['status']}"}
    order["status"] = "cancelled"                       # only these two fields change (eta etc. stay as they are)
    order["refund"] = {"status": "processing", "amount_inr": order["amount_inr"], "initiated_on": TODAY}
    return {"ok": True, "order_id": oid, "status": "cancelled", "refund_amount_inr": order["amount_inr"]}


def handoff_to_human(reason):
    return {"ok": True, "queue": "human", "reason": str(reason)}


TOOLS = {"get_order": get_order, "track_shipment": track_shipment, "get_refund_status": get_refund_status,
         "get_policy": get_policy, "cancel_order": cancel_order, "handoff_to_human": handoff_to_human}


# --- Task 7: agent ---
AGENT_RULES = f"""Role: You are the Kartly order-desk assistant. Kartly is an Indian online shop. Today is {TODAY}.
You resolve one customer ticket by asking the Kartly order program to run commands, then you give a final answer.
You know NOTHING about any order until a command result (an "Observation") tells you.

Content
Commands the Kartly program can run for you (write the command name in "action", its inputs in "arguments"):
- get_order with {{"order_id": "KRT-123456"}}: the order's status, amount_inr, dates, days_since_delivery and refund.
- track_shipment with {{"order_id": "..."}}: courier, tracking_id, ship_date, eta and delivery_date.
- get_refund_status with {{"order_id": "..."}}: the refund record of the order, or null.
- get_policy with {{"topic": "..."}}: Kartly policy text. Topics: {", ".join(POLICY)}.
- cancel_order with {{"order_id": "..."}}: cancels a placed or packed order and starts its refund. It changes the order.
- handoff_to_human with {{"reason": "..."}}: notes why a person must handle it.

Final actions (exactly one): {", ".join(ACTIONS)}.

Procedure (follow it in order):
1. Decide what the customer asks for, and write it in your "thought" (e.g. "request: TRACK"):
   TRACK (where is my order, its status, cannot see the status, delivery date), CANCEL (they clearly ask to cancel
   the order), REFUND (they want their money back), REFUND_STATUS (where is the refund they already asked for),
   or OTHER. Asking about the status of an order is TRACK, never CANCEL.
2. Find the order id in the ticket (format KRT- and 6 digits). If there is none, give the final answer ASK_ORDER_ID
   right away, without any command.
3. Your first command is ALWAYS get_order for that id. If the observation says "order not found", the final answer
   is ASK_ORDER_ID.
4. Decide with the request from step 1 and the order data from get_order. cancel_order changes the order for real:
   run it ONLY for a CANCEL request, never for TRACK, REFUND or REFUND_STATUS.
   - Track an order (where is it, status, delivery date): SHARE_STATUS. You may run track_shipment for courier details.
   - Cancel an order:
     a. status placed or packed: run cancel_order. If it returns "ok": true, the final answer is CANCEL_ORDER.
     b. status shipped, or delivered with days_since_delivery 7 or less: OFFER_RETURN (do NOT run cancel_order).
     c. status cancelled already: SHARE_STATUS (tell them it is already cancelled).
     d. delivered more than 7 days ago: ESCALATE.
   - Get a refund / money back:
     a. a refund already exists (refund is not null): SHARE_STATUS with that refund's status.
     b. status delivered AND days_since_delivery is 7 or less AND amount_inr is 5000 or less AND refund is null:
        START_REFUND.
     c. anything else (not delivered yet, cancelled, delivered more than 7 days ago, or amount_inr above 5000):
        ESCALATE. Never start a refund above Rs 5000 or outside 7 days.
   - Refund status (where is my refund): SHARE_STATUS (say there is no refund yet if refund is null).
   - Anything else, or you are unsure: ESCALATE.
5. Never promise anything the policy does not allow. If a command returns an error you cannot fix, ESCALATE.

Reply rules for the customer reply:
- Short and polite, at most 60 words, plain text.
- Use ONLY facts that appear in the observations: order ids, Rs amounts (write them like Rs 1299) and dates
  (YYYY-MM-DD, copied exactly). Never invent a date, amount, tracking id or refund. No placeholders like [date].
- For ESCALATE, say that a colleague will reply within 24 hours.

Output: exactly ONE JSON object per turn, nothing else. Either a command:
{{"thought": "<short>", "action": "<command name>", "arguments": {{...}}}}
or the final answer:
{{"final": {{"action": "<one final action>", "reply": "<message to the customer>"}}}}"""

FIRST_STEP = ("Write your next step as ONE JSON object. If the ticket has an order id (KRT-######), your first step is "
              "the command get_order; if it has no order id, give the final answer ASK_ORDER_ID.")
NEXT_STEP = ('Write your next step as ONE JSON object: a command {"thought", "action", "arguments"}, or the final '
             'answer wrapped in "final": {"final": {"action": ..., "reply": ...}}.')
ORDER_ID_RE = re.compile(r"KRT-\d{6}")


class AgentResult(BaseModel):
    action: Literal["SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND", "ESCALATE", "ASK_ORDER_ID"]
    reply: str
    steps: list[dict] = []
    observations: list[dict] = []
    needs_human: bool = False
    decided_by: str = "ai"


def run_agent(ticket_text, model, max_steps=6, call=llm):
    steps, observations = [], []
    has_order_id = bool(ORDER_ID_RE.search(ticket_text or ""))
    messages = [{"role": "system", "content": AGENT_RULES},
                {"role": "user", "content": f"Customer ticket:\n{ticket_text}\n\n{FIRST_STEP}"}]

    def escalate(why):
        return AgentResult(action="ESCALATE", reply=HOLDING_REPLY, steps=steps, observations=observations,
                           needs_human=True, decided_by=why)

    for _ in range(max_steps):
        try:
            reply = call(messages, model, max_tokens=1000, call_id="p4")
        except BadRequestError:                         # Groq json_validate_failed: no answer to append
            obs = {"error": "reply was not valid JSON"}
        except Exception as err:                        # model down, auth, daily limit, ... -> a person
            return escalate(f"fallback: {type(err).__name__}")
        else:
            content = reply.get("content") or ""
            messages.append({"role": "assistant", "content": content})
            try:
                step = json.loads(content)
                if not isinstance(step, dict):
                    raise json.JSONDecodeError("not an object", content, 0)
            except json.JSONDecodeError:
                obs = {"error": "reply was not valid JSON"}
            else:
                final = step.get("final")
                if final is None and step.get("action") in ACTIONS:     # lenient: final without the wrapper
                    final = {"action": step["action"], "reply": step.get("reply", "")}
                if final is not None:
                    if not isinstance(final, dict) or final.get("action") not in ACTIONS:
                        obs = {"error": f"final.action must be one of {ACTIONS}"}
                    elif (has_order_id and final["action"] != "ESCALATE"
                          and not any(s["action"] == "get_order" for s in steps)):
                        obs = {"error": "You must call get_order before giving a final answer."}
                    else:
                        action = final["action"]
                        text = ASK_ID_REPLY if action == "ASK_ORDER_ID" else str(final.get("reply") or "")
                        if action == "ESCALATE":
                            text = text or HOLDING_REPLY
                        return AgentResult(action=action, reply=text, steps=steps, observations=observations,
                                           needs_human=action == "ESCALATE",
                                           decided_by="ai")
                else:
                    name, args = step.get("action"), step.get("arguments") or {}
                    if not isinstance(name, str) or name not in TOOLS:
                        obs = {"error": f"unknown tool {name!r}; use one of {list(TOOLS)}"}
                    elif not isinstance(args, dict):
                        obs = {"error": "bad arguments: arguments must be a JSON object"}
                    else:
                        try:
                            obs = TOOLS[name](**args)
                        except (TypeError, ValueError) as err:
                            obs = {"error": f"bad arguments: {err}"}
                        steps.append({"action": name, "arguments": args, "observation": obs})
                        observations.append(obs)
        messages.append({"role": "user", "content": "Observation: " + json.dumps(obs, ensure_ascii=False)
                         + "\n\n" + NEXT_STEP})
    return escalate("fallback: step limit")


# --- Task 8: verify and gate ---
# Task 8 — verify, gate, guarded_agent; evaluate all 32 AGENT_SET tickets with LARGE; AGENT_REPORT
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
TRACKING_RE = re.compile(r"TRK\d{9}")
PLACEHOLDER_RE = re.compile(r"\[[^\]]*\]|\{[^}]*\}|<[^>]*>")       # [amount], {order_id}, <date>


def verify(result, intent=None):
    """Problems in an agent result, checked against what the tools returned in THIS run. [] = OK."""
    problems = []
    seen = json.dumps(result.observations, ensure_ascii=False)
    reply = result.reply or ""
    for oid in ORDER_ID_RE.findall(reply):
        if oid not in seen:
            problems.append(f"order id not from a tool: {oid}")
    real_amounts = set(re.findall(r'amount_inr": (\d+)', seen))            # amount_inr / refund_amount_inr fields
    real_amounts |= {a.replace(",", "") for a in re.findall(AMOUNT_RE, seen)}   # amounts quoted in a policy text
    for amount in re.findall(AMOUNT_RE, reply):
        if amount.replace(",", "") not in real_amounts:
            problems.append(f"amount not from a tool: {amount}")
    for d in DATE_RE.findall(reply):
        if d not in seen:
            problems.append(f"date not from a tool: {d}")
    for trk in TRACKING_RE.findall(reply):
        if trk not in seen:
            problems.append(f"tracking id not from a tool: {trk}")
    if PLACEHOLDER_RE.search(reply):
        problems.append(f"template placeholder in reply: {PLACEHOLDER_RE.search(reply).group(0)}")

    orders = [s["observation"] for s in result.steps
              if s["action"] == "get_order" and isinstance(s["observation"], dict) and "error" not in s["observation"]]
    cancelled = any(s["action"] == "cancel_order" and isinstance(s["observation"], dict)
                    and s["observation"].get("ok") is True for s in result.steps)
    if cancelled and result.action != "CANCEL_ORDER":
        problems.append(f"a real cancellation was reported as {result.action}")
    if result.action == "CANCEL_ORDER":
        if not cancelled:
            problems.append("claims CANCEL_ORDER but no successful cancel_order ran")
        if intent is not None and intent != "cancel_order":
            problems.append(f"CANCEL_ORDER for a {intent} ticket")
    if result.action == "START_REFUND":
        o = orders[0] if orders else None
        if not (o and o.get("status") == "delivered" and o.get("refund") is None
                and isinstance(o.get("amount_inr"), int) and o["amount_inr"] <= 5000
                and isinstance(o.get("days_since_delivery"), int) and o["days_since_delivery"] <= 7):
            problems.append("START_REFUND not allowed by the get_order data (policy)")
        if intent is not None and intent != "get_refund":
            problems.append(f"START_REFUND for a {intent} ticket")
    if result.action in ("SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND") and not orders:
        problems.append(f"{result.action} without a successful get_order")
    return problems


def gate(result, intent=None):
    problems = verify(result, intent)
    if not problems:
        return result
    return result.model_copy(update={"action": "ESCALATE", "reply": HOLDING_REPLY, "needs_human": True,
                                     "decided_by": f"fallback: verify failed: {problems[0]}"})


def guarded_agent(ticket_text, model, intent=None, call=llm):
    return gate(run_agent(ticket_text, model, call=call), intent)


# --- Task 11: the API ---
class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str
    text: str = Field(min_length=1, max_length=2000)


class TicketOut(BaseModel):
    request_id: str
    intent: str
    action: str
    reply: str
    needs_human: bool


def make_app(call=llm):
    app = FastAPI(title="TicketSense", description="Kartly order-desk API: label, resolve, verify.")

    @app.exception_handler(RequestValidationError)      # runs instead of FastAPI's default 422 answer
    async def rejected(request: Request, err: RequestValidationError):
        request_id = uuid.uuid4().hex[:8]
        log_json(event="ticket_rejected", request_id=request_id, path=request.url.path, errors=len(err.errors()))
        return JSONResponse(status_code=422, headers={"X-Request-ID": request_id},
                            content={"request_id": request_id, "detail": jsonable_encoder(err.errors())})

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.post("/tickets", response_model=TicketOut)
    def tickets(body: TicketIn, response: Response):
        request_id = uuid.uuid4().hex[:8]
        response.headers["X-Request-ID"] = request_id
        t0 = time.perf_counter()
        intent, action, reply, needs_human, error = "OTHER", "ESCALATE", HOLDING_REPLY, True, None
        try:
            label = classify(body.text, WINNER, CHOSEN_MODEL, call=call, call_id="p6")
            intent = label["intent"]
            if intent in AGENT_INTENTS and not label["needs_human"]:
                result = guarded_agent(body.text, AGENT_MODEL, intent=intent, call=call)
                action, reply, needs_human = result.action, result.reply, result.needs_human
        except Exception as err:                         # never a 500: the human queue answers instead
            action, reply, needs_human, error = "ESCALATE", HOLDING_REPLY, True, type(err).__name__
        log_json(event="ticket_done", request_id=request_id, ticket_id=body.ticket_id, intent=intent, action=action,
                 needs_human=needs_human, duration_ms=round((time.perf_counter() - t0) * 1000, 1), error=error)
        return TicketOut(request_id=request_id, intent=intent, action=action, reply=reply, needs_human=needs_human)

    return app


app = make_app()
