"""
Vera message engine — deterministic, context-grounded FastAPI implementation.

Run:
    pip install -r requirements.txt
    uvicorn app:app --host 0.0.0.0 --port 8080

The engine uses only context pushed by the judge. It does not call external APIs
or an LLM at runtime. In-memory state is intentional for the challenge harness.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictStr

log = logging.getLogger("vera")
logging.basicConfig(level=logging.INFO)

START = time.time()
LOCK = threading.RLock()
SCOPES = {"category", "merchant", "customer", "trigger"}
CTX: dict[str, dict[str, dict[str, Any]]] = {s: {} for s in SCOPES}
SENT: set[tuple[str, str]] = set()             # (recipient, suppression key)
SENT_TRG: set[tuple[str, str]] = set()         # (trigger id, recipient)
LAST_SENT: dict[str, datetime] = {}
CONV: dict[str, dict[str, Any]] = {}
MUTED: set[str] = set()
AUTO_N: dict[str, int] = {}
APPROACH_VERSION = "2.0.0"

app = FastAPI(title="Vera bot", version=APPROACH_VERSION)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def dig(data: Any, *paths: str, default: Any = None) -> Any:
    for path in paths:
        cur = data
        for key in path.split("."):
            cur = cur.get(key) if isinstance(cur, dict) else None
            if cur is None:
                break
        if cur is not None and cur != "" and cur != [] and cur != {}:
            return cur
    return default


def get_context(scope: str, context_id: Optional[str]) -> dict[str, Any]:
    if not context_id:
        return {}
    entry = CTX.get(scope, {}).get(str(context_id))
    return entry.get("payload", {}) if entry else {}


def parse_ts(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fmt_date(value: Any) -> str:
    dt = parse_ts(value)
    return f"{dt.day} {dt.strftime('%b')}" if dt else ""


def fmt_time(value: Any) -> str:
    dt = parse_ts(value)
    if not dt:
        return ""
    hour = dt.hour % 12 or 12
    return f"{hour}{':' + str(dt.minute).zfill(2) if dt.minute else ''}{'am' if dt.hour < 12 else 'pm'}"


def clean_join(*parts: Any) -> str:
    # Preserve meaningful 0 and False; omit only absent/blank values.
    return " ".join(str(p).strip() for p in parts
                    if p is not None and str(p).strip() != "")


def human(value: Any) -> str:
    return str(value or "").replace("_", " ").strip()


def number(value: Any) -> str:
    try:
        return f"{int(float(value)):,}"
    except (TypeError, ValueError):
        return str(value) if value is not None else ""


def percent(value: Any, signed: bool = False) -> str:
    try:
        n = float(value) * 100
    except (TypeError, ValueError):
        return str(value) if value is not None else ""
    magnitude = f"{abs(n):.0f}%" if abs(n) >= 10 or abs(n).is_integer() else f"{abs(n):.1f}%"
    return (("+" if n >= 0 else "-") + magnitude) if signed else magnitude


def first_sentences(text: Any, limit: int = 190) -> str:
    text = str(text or "").strip()
    out = ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if not sentence:
            continue
        if out and len(out) + len(sentence) + 1 > limit:
            break
        if not out and len(sentence) > limit:
            return sentence[:limit].rsplit(" ", 1)[0]
        out = clean_join(out, sentence)
    return out


def first_name(full: Any) -> str:
    value = re.sub(r"^(dr\.?|mr\.?|ms\.?|mrs\.?)\s+", "", str(full or "").strip(), flags=re.I)
    return value.split()[0] if value else ""


def category_offer(category: dict, keyword: Optional[str] = None) -> Optional[str]:
    catalog = category.get("offer_catalog", [])
    if not isinstance(catalog, list):
        return None
    for offer in catalog:
        if not isinstance(offer, dict):
            continue
        title = str(offer.get("title") or "").strip()
        if (offer.get("type") == "service_at_price" or "@" in title) and title:
            if not keyword or keyword.lower() in title.lower():
                return title
    return None


def active_offers(merchant: dict) -> list[str]:
    offers = merchant.get("offers", [])
    if not isinstance(offers, list):
        return []
    return [str(o["title"]).strip() for o in offers
            if isinstance(o, dict) and o.get("status") == "active"
            and isinstance(o.get("title"), str) and o["title"].strip()]


def customer_consent_ok(customer: dict, trigger_kind: str) -> bool:
    if not customer or not isinstance(customer, dict):
        return False
    consent = customer.get("consent") or {}
    preferences = customer.get("preferences") or {}
    if preferences.get("reminder_opt_in") is False:
        return False
    scopes = consent.get("scope") or []
    if isinstance(scopes, str):
        scopes = [scopes]
    if not isinstance(scopes, (list, tuple, set)):
        return False
    scopes = {str(value) for value in scopes if isinstance(value, str) and value}
    if not scopes:
        return False
    # Consent must cover the purpose. Never treat generic scope as blanket consent.
    purpose_map = {
        "recall_due": {"recall_reminders"},
        "customer_lapsed_soft": {"recall_reminders"},
        "customer_lapsed_hard": {"recall_reminders"},
        "appointment_tomorrow": {"appointment_reminders"},
    }
    required = purpose_map.get(trigger_kind, set())
    return not required or bool(required.intersection(scopes))


def muted(recipient: str, merchant_id: Optional[str], customer_id: Optional[str]) -> bool:
    return any(x and x in MUTED for x in (recipient, merchant_id, customer_id))


def make_context(category: dict, merchant: dict, trigger: dict,
                 customer: Optional[dict], now: str) -> dict[str, Any]:
    category = category or {}
    merchant = merchant or {}
    trigger = trigger or {}
    customer = customer or {}
    payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    identity = merchant.get("identity") if isinstance(merchant.get("identity"), dict) else {}
    slug = str(merchant.get("category_slug") or category.get("slug") or "").lower()
    owner = first_name(identity.get("owner_first_name"))
    biz = identity.get("name") or "your business"
    salutation = (f"Dr. {owner}" if slug == "dentists" and owner else owner) or biz
    perf = merchant.get("performance") if isinstance(merchant.get("performance"), dict) else {}
    aggregate = merchant.get("customer_aggregate") if isinstance(merchant.get("customer_aggregate"), dict) else {}
    peer = category.get("peer_stats") if isinstance(category.get("peer_stats"), dict) else {}
    offers = active_offers(merchant)
    # Triggers may carry the selected digest item inline (top_item) or refer to
    # an item in the category digest by id. Support both documented shapes.
    inline_item = payload.get("top_item")
    item_id = dig(payload, "top_item_id", "digest_item_id", "alert_id", "item_id")
    digest = category.get("digest") if isinstance(category.get("digest"), list) else []
    item = inline_item if isinstance(inline_item, dict) else next(
        (i for i in digest if isinstance(i, dict) and i.get("id") == item_id), None
    )
    languages = [str(x).lower() for x in (identity.get("languages") or [])]
    return {
        "cat": category, "merchant": merchant, "trigger": trigger, "customer": customer,
        "payload": payload, "slug": slug, "owner": owner, "biz": biz, "sal": salutation,
        "perf": perf, "aggregate": aggregate, "peer": peer, "offers": offers,
        "offer": offers[0] if offers else None, "item": item, "now": now,
        "noun": {"dentists": "patient", "gyms": "member", "salons": "client",
                 "restaurants": "customer", "pharmacies": "customer"}.get(slug, "customer"),
        "hi": "hi" in languages and slug in {"salons", "restaurants", "gyms"},
    }


def ask(x: dict, english: str, hindi: str) -> str:
    return hindi if x["hi"] else english


# ---------------------------------------------------------------------------
# Deterministic composers. Every claim is sourced from pushed context.
# ---------------------------------------------------------------------------
def compose_digest(x: dict) -> Optional[dict]:
    item = x["item"]
    if not item or not item.get("source") or not item.get("title"):
        return None
    segment = str(item.get("patient_segment") or "")
    tie = ""
    cohort = x["aggregate"].get("high_risk_adult_count")
    if "high_risk" in segment and cohort:
        tie = f"Relevant to your {number(cohort)} high-risk adult patients."
    elif segment:
        tie = f"Most relevant if you see {human(segment)}."
    trial = f" ({number(item['trial_n'])}-patient trial)" if item.get("trial_n") else ""
    action = str(item.get("actionable") or "").strip().rstrip(".")
    body = clean_join(
        f"{x['sal']}, {item['source']}: {item['title']}{trial}.",
        tie, f"{action}." if action else "",
        ask(x, f"Want me to pull the abstract and draft a {x['noun']}-ready WhatsApp? Reply YES.",
            f"Abstract nikaal ke {x['noun']}-ready WhatsApp draft bana doon? Reply YES.")
    )
    return {"body": body, "cta": "binary_yes_stop", "fact": item["title"],
            "rationale": "One research-digest item, cited source and only supplied trial/cohort facts."}


def compose_regulation(x: dict) -> Optional[dict]:
    item = x["item"]
    if not item or not item.get("source"):
        return None
    deadline = parse_ts(x["payload"].get("deadline_iso"))
    timing = ""
    now = parse_ts(x["now"])
    if deadline:
        days = (deadline - now).days if now else None
        timing = (f" in {days} days ({fmt_date(deadline.isoformat())})"
                  if days is not None and 0 <= days <= 60
                  else f" effective {fmt_date(deadline.isoformat())}")
    summary = first_sentences(item.get("summary"), 210)
    actionable = str(item.get("actionable") or "").strip().rstrip(".")
    return {"body": clean_join(f"{x['sal']}, heads-up ({item['source']}):",
                               summary, f"{actionable}{timing}." if actionable else "",
                               ask(x, "Want me to draft the 3-line SOP/checklist? Reply YES.",
                                   "3-line SOP/checklist draft kar doon? Reply YES.")),
            "cta": "binary_yes_stop", "fact": item.get("title", ""),
            "rationale": "Compliance message uses the supplied source, summary and deadline only."}


def compose_cde(x: dict) -> Optional[dict]:
    item = x["item"]
    if not item or not item.get("title") or not item.get("date"):
        return None
    date = fmt_date(item.get("date"))
    time_text = fmt_time(item.get("date"))
    credits = f" ({item['credits']} credits)" if item.get("credits") is not None else ""
    actionable = str(item.get("actionable") or "").strip().rstrip(".")
    return {"body": clean_join(f"{x['sal']}, upcoming CDE event - {item['title']} on {date}"
                               f"{', ' + time_text if time_text else ''}{credits}.",
                               first_sentences(item.get("summary"), 120),
                               f"{actionable}." if actionable else "",
                               ask(x, "Want me to add it to your calendar and send a reminder that morning? Reply YES.",
                                   "Calendar me add karke us din reminder bhej doon? Reply YES.")),
            "cta": "binary_yes_stop", "fact": item["title"],
            "rationale": "CDE event uses the supplied title, date and credits."}


def compose_perf_dip(x: dict) -> Optional[dict]:
    p, perf, peer = x["payload"], x["perf"], x["peer"]
    metric = str(p.get("metric") or "calls")
    delta = p.get("delta_pct")
    if delta is None:
        return None
    window = str(p.get("window") or "7d")
    baseline = f" (baseline {p['vs_baseline']})" if p.get("vs_baseline") is not None else ""
    peer_key = "avg_" + metric + "_30d"
    if window == "30d" and perf.get(metric) is not None and peer.get(peer_key) is not None:
        head = (f"{x['sal']}, your {metric} ({number(perf[metric])} in "
                f"{number(perf.get('window_days', 30))} days) are "
                f"{percent(abs(float(delta)))} below the peer average of {number(peer[peer_key])}.")
    else:
        head = f"{x['sal']}, {metric} are down {percent(abs(float(delta)))} over {window}{baseline}."
    offer = x["offer"] or category_offer(x["cat"])
    if offer:
        cta = ask(x, f"Want me to push {offer} to nearby searchers today? Reply YES.",
                  f"{offer} nearby searchers ko aaj push kar doon? Reply YES.")
    else:
        cta = ask(x, "Want me to set up a category-fit service offer? Reply YES.",
                  "Category ke hisaab se service offer set up kar doon? Reply YES.")
    return {"body": clean_join(head, cta), "cta": "binary_yes_stop",
            "fact": f"{metric} {percent(delta, True)} in {window}",
            "rationale": "Performance dip is anchored to the trigger delta; CTA uses the merchant's live offer when available."}


def compose_seasonal_dip(x: dict) -> Optional[dict]:
    p = x["payload"]
    if p.get("delta_pct") is None:
        return None
    now = parse_ts(x["now"])
    month = now.month if now else None
    beat = None
    for b in x["cat"].get("seasonal_beats", []) if isinstance(x["cat"].get("seasonal_beats"), list) else []:
        if not isinstance(b, dict):
            continue
        # Use a supplied beat only when its month range explicitly contains current month.
        match = re.search(r"([A-Za-z]{3})\s*[-–]\s*([A-Za-z]{3})", str(b.get("month_range") or ""))
        if match and month:
            months = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]
            try:
                a, z = months.index(match.group(1).lower()), months.index(match.group(2).lower())
                m = month - 1
                if (a <= z and a <= m <= z) or (a > z and (m >= a or m <= z)):
                    beat = b
                    break
            except ValueError:
                pass
    metric = human(p.get("metric") or "views")
    body = clean_join(f"{x['sal']}, {metric} are down {percent(abs(float(p['delta_pct'])))} this period.",
                      f"{beat.get('note')}." if beat and beat.get("note") else "",
                      ask(x, "Want me to draft a customer-retention idea for this period? Reply YES.",
                          "Is period ke liye customer-retention idea draft kar doon? Reply YES."))
    return {"body": body, "cta": "binary_yes_stop", "fact": f"{metric} down {percent(p['delta_pct'])}",
            "rationale": "Seasonal framing is used only when a supplied seasonal beat matches the current month."}


def compose_renewal(x: dict) -> Optional[dict]:
    p = x["payload"]
    days = p.get("days_remaining")
    if days is None:
        days = x["merchant"].get("subscription", {}).get("days_remaining")
    if days is None:
        return None
    plan = p.get("plan") or x["merchant"].get("subscription", {}).get("plan") or "plan"
    proof = ""
    if x["perf"].get("views") is not None and x["perf"].get("calls") is not None:
        proof = f"Last {number(x['perf'].get('window_days', 30))} days: {number(x['perf']['views'])} views, {number(x['perf']['calls'])} calls."
    amount = f" (₹{number(p['renewal_amount'])})" if p.get("renewal_amount") is not None else ""
    return {"body": clean_join(f"{x['sal']}, your {plan} plan has {number(days)} days left{amount}.",
                               proof, "Renewing on time helps avoid a gap in your plan.",
                               ask(x, "Want me to start the renewal now? Reply YES.",
                                   "Renewal abhi start kar doon? Reply YES.")),
            "cta": "binary_yes_stop", "fact": f"{plan} plan, {days} days remaining",
            "rationale": "Renewal reminder uses the supplied plan and remaining days."}


def compose_festival(x: dict) -> Optional[dict]:
    p = x["payload"]
    festival = p.get("festival")
    date = fmt_date(p.get("date"))
    if not festival or not date:
        return None
    relevance = p.get("category_relevance") or []
    if relevance and x["slug"] not in relevance:
        return None
    seasonal_beats = x["cat"].get("seasonal_beats", [])
    if not isinstance(seasonal_beats, list):
        seasonal_beats = []
    beat = next((b for b in seasonal_beats
                 if isinstance(b, dict) and any(w in (str(b.get("note", "")) + str(b.get("month_range", ""))).lower()
                                                 for w in (str(festival).lower(), "diwali", "festival"))), None)
    days = p.get("days_until")
    near = f" - {days} days away" if isinstance(days, int) and 0 <= days <= 45 else ""
    return {"body": clean_join(f"{x['sal']}, {festival} is on {date}{near}.",
                               f"{beat['note']}." if beat and beat.get("note") else "",
                               f"Your {x['offer']} is a natural festive hook." if x["offer"] else "",
                               ask(x, "Want me to draft the festive post? Reply YES.",
                                   "Festive post draft kar doon? Reply YES.")),
            "cta": "binary_yes_stop", "fact": f"{festival} on {date}",
            "rationale": "Festival relevance is checked against category and supplied event date."}


def compose_curious(x: dict) -> dict:
    label = {"dentists":"treatment", "salons":"service", "restaurants":"dish",
             "gyms":"class", "pharmacies":"product"}.get(x["slug"], "service")
    guess = f" Is it {x['offers'][0]} or {x['offers'][1]}?" if len(x["offers"]) >= 2 else (
        f" Is it {x['offer']}?" if x["offer"] else "")
    return {"body": clean_join(f"Hi {x['owner'] or 'there'}! Quick one - which {label} has been asked for most at {x['biz']} recently?{guess}",
                               "I'll turn your answer into a Google post draft for customers."),
            "cta": "open_ended", "fact": "merchant demand check-in",
            "rationale": "Low-friction curiosity question uses merchant identity and live offers."}


def compose_winback(x: dict) -> Optional[dict]:
    p = x["payload"]
    days = p.get("days_since_expiry")
    if days is None:
        return None
    extra = (f" and {number(p['lapsed_customers_added_since_expiry'])} more customers have lapsed"
             if p.get("lapsed_customers_added_since_expiry") else "")
    dip = f"; calls are down {percent(abs(float(p['perf_dip_pct'])))}" if p.get("perf_dip_pct") is not None else ""
    return {"body": clean_join(f"{x['sal']}, it's been {number(days)} days since your plan lapsed{dip}{extra}.",
                               ask(x, "Want me to help start reactivation? Reply YES.",
                                   "Reactivation start karne mein help kar doon? Reply YES.")),
            "cta": "binary_yes_stop", "fact": f"plan lapsed {days} days ago",
            "rationale": "Winback uses the exact supplied lapse duration and optional performance/customer facts."}


def compose_review_theme(x: dict) -> Optional[dict]:
    p = x["payload"]
    count, theme = p.get("occurrences_30d"), p.get("theme")
    if count is None or not theme:
        return None
    reviews = x["merchant"].get("review_themes", [])
    found = next((r for r in reviews if isinstance(r, dict) and r.get("theme") == theme), {})
    quote = p.get("common_quote") or found.get("common_quote")
    trend = f" and it is {p['trend']}" if p.get("trend") else ""
    quote_text = f' - "{quote}".' if quote else "."
    positive = found.get("sentiment") == "pos"
    cta = ("Want me to turn this positive theme into a Google post? Reply YES."
           if positive else "Want me to draft public replies and a quick fix checklist? Reply YES.")
    return {"body": clean_join(f"{x['sal']}, {number(count)} reviews in the last 30 days mention {human(theme)}{trend}{quote_text}",
                               ask(x, cta, "Is review theme par Google post draft kar doon? Reply YES.")),
            "cta": "binary_yes_stop", "fact": f"{count} reviews on {theme}",
            "rationale": "Review theme count and optional quote are drawn from the trigger/merchant context."}


def compose_milestone(x: dict) -> Optional[dict]:
    p = x["payload"]
    current, target = p.get("value_now"), p.get("milestone_value")
    if current is None or target is None:
        return None
    try:
        gap = int(target) - int(current)
    except (TypeError, ValueError):
        return None
    metric = human(p.get("metric") or "review_count")
    peer = x["peer"].get("avg_review_count")
    benchmark = f" (peer average is {number(peer)})." if peer is not None else ""
    return {"body": clean_join(f"{x['sal']}, you're at {number(current)} {metric} - {number(abs(gap))} {'short of' if gap >= 0 else 'above'} {number(target)}.{benchmark}",
                               ask(x, "Want me to draft a 2-line review request for recent customers? Reply YES.",
                                   "Recent customers ke liye 2-line review request draft kar doon? Reply YES.")),
            "cta": "binary_yes_stop", "fact": f"{current}/{target} {metric}",
            "rationale": "Milestone gap is calculated from supplied current and target values."}


def compose_planning(x: dict) -> Optional[dict]:
    topic = str(x["payload"].get("intent_topic") or "").lower()
    if not topic:
        return None
    offer = x["offer"]
    if not offer:
        offer = category_offer(x["cat"])
    if not offer:
        return None
    return {"body": clean_join(f"{x['sal']}, for {human(topic)}, your live offer {offer} is the safest starting point.",
                               "Want me to draft a simple promotion plan around it? Reply YES."),
            "cta": "binary_yes_stop", "fact": offer,
            "rationale": "Planning suggestion is anchored to the merchant's live offer or category service-price catalog."}


def compose_ipl(x: dict) -> Optional[dict]:
    p = x["payload"]
    match = p.get("match")
    venue = p.get("venue")
    if not match or not venue:
        return None
    when = fmt_time(p.get("match_time_iso"))
    share = ""
    delivery, dinein = x["aggregate"].get("delivery_orders_30d"), x["aggregate"].get("dine_in_orders_30d")
    if delivery is not None and dinein is not None and (float(delivery) + float(dinein)) > 0:
        total = float(delivery) + float(dinein)
        share = f"Delivery is about {round(float(delivery) * 100 / total)}% of your orders in the last 30 days."
    return {"body": clean_join(f"{x['sal']}, {match} at {venue}{', ' + when if when else ''}.",
                               share,
                               ask(x, "Want me to draft a match-night post around your live offer? Reply YES.",
                                   "Live offer ke around match-night post draft kar doon? Reply YES.")),
            "cta": "binary_yes_stop", "fact": str(match),
            "rationale": "Match message uses only supplied match details and merchant order mix."}


def compose_customer(x: dict) -> Optional[dict]:
    customer = x["customer"]
    if not customer:
        return None
    name = dig(customer, "identity.name", default="")
    if not name or str(name).startswith("("):
        return None
    p = x["payload"]
    kind = str(x["trigger"].get("kind") or "")
    if kind in {"recall_due", "customer_lapsed_soft", "customer_lapsed_hard"}:
        due = fmt_date(p.get("due_date"))
        last = fmt_date(dig(customer, "relationship.last_visit", default=p.get("last_visit")))
        offer = x["offer"]
        if not due or not last or not offer:
            return None
        return {"body": clean_join(f"Hi {first_name(name)}, Dr. {x['owner'] or x['biz']}'s clinic here. Your last visit was {last}; your recall is due around {due}.",
                                   f"Our current service is {offer}.",
                                   "Would you like us to share available appointment slots? Reply YES."),
                "cta": "binary_yes_stop", "fact": f"recall due {due}",
                "rationale": "Customer recall is sent only with consent, last-visit/due dates and a live merchant offer."}
    if kind == "appointment_tomorrow":
        appointment = p.get("appointment_at")
        if not appointment:
            return None
        return {"body": f"Hi {first_name(name)}, a reminder from {x['biz']}: your appointment is scheduled for {fmt_date(appointment)} at {fmt_time(appointment)}. Please reply if you need to make a change.",
                "cta": "open_ended", "fact": f"appointment {appointment}",
                "rationale": "Appointment reminder uses the supplied appointment timestamp."}
    return None


COMPOSERS = {
    "research_digest": compose_digest,
    "research_digest_release": compose_digest,
    "category_research_digest_release": compose_digest,
    "regulation_change": compose_regulation,
    "regulation": compose_regulation,
    "cde_event": compose_cde,
    "perf_dip": compose_perf_dip,
    "seasonal_dip": compose_seasonal_dip,
    "renewal_due": compose_renewal,
    "renewal": compose_renewal,
    "festival": compose_festival,
    "festival_upcoming": compose_festival,
    "curious_ask_due": compose_curious,
    "curious": compose_curious,
    "winback": compose_winback,
    "plan_lapsed": compose_winback,
    "ipl_match": compose_ipl,
    "review_theme_emerged": compose_review_theme,
    "milestone_reached": compose_milestone,
    "planning": compose_planning,
    "recall_due": compose_customer,
    "customer_lapsed_soft": compose_customer,
    "customer_lapsed_hard": compose_customer,
    "appointment_tomorrow": compose_customer,
}


def compose(category: dict, merchant: dict, trigger: dict,
            customer: Optional[dict] = None, now: Optional[str] = None) -> Optional[dict]:
    kind = str(trigger.get("kind") or "")
    composer = COMPOSERS.get(kind)
    if not composer:
        return None
    x = make_context(category, merchant, trigger, customer, now or iso_now())
    result = composer(x)
    if not result or not str(result.get("body") or "").strip():
        return None
    body = re.sub(r"https?://\S+", "", result["body"]).strip()
    result["body"] = body
    result["send_as"] = "merchant_on_behalf" if customer else "vera"
    return result


# ---------------------------------------------------------------------------
# API request models
# ---------------------------------------------------------------------------
class ContextRequest(BaseModel):
    scope: StrictStr
    context_id: StrictStr
    version: int = Field(ge=1, strict=True)
    payload: dict[str, Any]
    delivered_at: Optional[StrictStr] = None


class TickRequest(BaseModel):
    now: StrictStr
    available_triggers: list[StrictStr] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: StrictStr
    merchant_id: Optional[StrictStr] = None
    customer_id: Optional[StrictStr] = None
    from_role: StrictStr
    message: StrictStr
    received_at: Optional[StrictStr] = None
    turn_number: int = Field(default=1, ge=1, strict=True)


@app.exception_handler(RequestValidationError)
async def malformed_request_handler(request, exc):
    # The challenge contract specifies HTTP 400 for malformed JSON/shapes.
    return JSONResponse(status_code=400, content={
        "accepted": False,
        "reason": "malformed_request",
        "details": "Request body does not match the endpoint schema.",
    })


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/v1/healthz")
async def healthz():
    with LOCK:
        counts = {scope: len(CTX[scope]) for scope in SCOPES}
    return {"status": "ok", "uptime_seconds": int(time.time() - START),
            "contexts_loaded": counts}


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": os.getenv("TEAM_NAME", "Vera Team"),
        "team_members": [x.strip() for x in os.getenv("TEAM_MEMBERS", "").split(",") if x.strip()],
        "model": "deterministic-rule-engine",
        "approach": "four-context deterministic composer with grounded trigger dispatch and stateful reply handling",
        "contact_email": os.getenv("CONTACT_EMAIL", ""),
        "version": APPROACH_VERSION,
        "submitted_at": os.getenv("SUBMITTED_AT", ""),
    }


@app.post("/v1/context")
async def push_context(body: ContextRequest):
    if body.scope not in SCOPES:
        raise HTTPException(status_code=400, detail={"accepted": False, "reason": "invalid_scope",
                                                     "details": f"scope must be one of {sorted(SCOPES)}"})
    if not body.context_id.strip():
        raise HTTPException(status_code=400, detail={"accepted": False, "reason": "invalid_context_id"})
    with LOCK:
        current = CTX[body.scope].get(body.context_id)
        if current and body.version == current["version"]:
            # Same (scope, id, version) is an idempotent no-op.
            return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}",
                    "stored_at": current.get("delivered_at") or iso_now()}
        if current and body.version < current["version"]:
            return JSONResponse(status_code=409, content={
                "accepted": False, "reason": "stale_version",
                "current_version": current["version"],
            })
        # Higher version replaces atomically; do not merge stale fields.
        CTX[body.scope][body.context_id] = {
            "version": body.version, "payload": body.payload,
            "delivered_at": body.delivered_at,
        }
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": iso_now()}


def trigger_expired(trigger: dict, now: str) -> bool:
    expiry = parse_ts(trigger.get("expires_at"))
    current = parse_ts(now)
    return bool(expiry and current and expiry < current)


def make_template_name(kind: str) -> str:
    safe = re.sub(r"[^a-z0-9]+", "_", kind.lower()).strip("_") or "generic"
    return f"vera_{safe}_v1"


@app.post("/v1/tick")
async def tick(body: TickRequest):
    actions: list[dict[str, Any]] = []
    current_now = body.now or iso_now()
    with LOCK:
        trigger_ids = list(body.available_triggers)
        for trigger_id in trigger_ids:
            if len(actions) >= 20:
                break
            trigger = get_context("trigger", trigger_id)
            if not trigger or trigger_expired(trigger, current_now):
                continue
            trigger_payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
            merchant_id = trigger.get("merchant_id") or trigger_payload.get("merchant_id")
            customer_id = (trigger.get("customer_id") or trigger_payload.get("customer_id")
                           or trigger_payload.get("patient_id"))
            customer_scope = trigger.get("scope") == "customer" or bool(customer_id)
            merchant = get_context("merchant", merchant_id)
            customer = get_context("customer", customer_id) if customer_scope else {}
            category_id = merchant.get("category_slug") or trigger_payload.get("category")
            category = get_context("category", category_id)
            if not merchant or not category:
                continue
            if customer_scope:
                if not customer or not customer_consent_ok(customer, str(trigger.get("kind") or "")):
                    continue
                # A customer record is merchant-scoped; never message a customer
                # using a different merchant's trigger.
                customer_merchant = customer.get("merchant_id")
                if customer_merchant and str(customer_merchant) != str(merchant_id):
                    continue
            recipient = str(customer_id or merchant_id or "")
            if not recipient or muted(recipient, str(merchant_id or ""), str(customer_id or "")):
                continue
            suppression_key = str(trigger.get("suppression_key") or trigger_id)
            if (recipient, suppression_key) in SENT or (trigger_id, recipient) in SENT_TRG:
                continue
            if trigger.get("scope") == "customer" and not customer:
                continue
            result = compose(category, merchant, trigger, customer if customer_scope else None, current_now)
            if not result:
                continue
            # A unique deterministic conversation id for this trigger/recipient.
            conversation_id = f"conv_{trigger_id}_{recipient}"
            if conversation_id in CONV:
                continue
            name = dig(merchant, "identity.name", default="")
            template_name = make_template_name(str(trigger.get("kind") or "generic"))
            # First outbound must be template-based; body remains available to judge.
            action = {
                "conversation_id": conversation_id,
                "merchant_id": merchant_id,
                "customer_id": customer_id if customer_scope else None,
                "send_as": result["send_as"],
                "trigger_id": trigger_id,
                "template_name": template_name,
                "template_params": [str(name), str(result.get("fact") or ""), result["body"]],
                "body": result["body"],
                "cta": result["cta"],
                "suppression_key": suppression_key,
                "rationale": result["rationale"],
            }
            CONV[conversation_id] = {
                "merchant_id": merchant_id, "customer_id": customer_id if customer_scope else None,
                "recipient": recipient, "trigger_id": trigger_id, "kind": trigger.get("kind"),
                "scope": trigger.get("scope", "merchant"), "send_as": result["send_as"],
                "last_body": result["body"], "cta": result["cta"], "turns": [],
                "status": "open", "created_at": current_now, "last_action": "send",
                "accepted": False, "qualifying_turns": 0,
            }
            SENT.add((recipient, suppression_key))
            SENT_TRG.add((trigger_id, recipient))
            LAST_SENT[recipient] = parse_ts(current_now) or datetime.now(timezone.utc)
            actions.append(action)
    return {"actions": actions}


# ---------------------------------------------------------------------------
# Reply intent detection
# ---------------------------------------------------------------------------
AUTO_PATTERNS = (
    r"thank you for contacting", r"thanks for contacting", r"we have received your message",
    r"our business hours", r"will get back to you", r"we are currently unavailable",
    r"auto.?reply", r"automatic reply", r"this is an automated", r"out of office",
    r"आपके संदेश", r"आपसे जल्द संपर्क",
)
STOP_PATTERNS = (r"\bstop\b", r"\bunsubscribe\b", r"\bdon't message\b",
                 r"\bdo not message\b", r"\bremove me\b", r"\bopt.?out\b")
NO_PATTERNS = (r"\bno thanks\b", r"\bnot interested\b", r"\bno\b", r"\bnot now\b",
               r"\bskip\b", r"\b不要\b")
YES_PATTERNS = (r"\byes\b", r"\byeah\b", r"\byep\b", r"\bsure\b", r"\bok(?:ay)?\b",
                r"\blet'?s do it\b", r"\bgo ahead\b", r"\bi want to\b",
                r"\binterested\b", r"\bsend it\b", r"\bdo it\b", r"\bstart\b")
BUSY_PATTERNS = (r"\blater\b", r"\bbusy\b", r"\bnot now\b", r"\bcall me later\b",
                 r"\bremind me\b", r"\btomorrow\b", r"\bnext week\b")
ABUSE_WORDS = {"idiot", "stupid", "shut up", "bloody", "bakwas", "bewakoof"}


def matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text, re.I) for pattern in patterns)


def classify_reply(message: str) -> str:
    text = str(message or "").strip().lower()
    if not text:
        return "empty"
    if matches_any(text, AUTO_PATTERNS):
        return "auto"
    if matches_any(text, STOP_PATTERNS):
        return "stop"
    if matches_any(text, BUSY_PATTERNS):
        return "busy"
    if matches_any(text, NO_PATTERNS):
        return "no"
    if matches_any(text, YES_PATTERNS):
        return "yes"
    if any(word in text for word in ABUSE_WORDS):
        return "hostile"
    return "question"


@app.post("/v1/reply")
async def reply(body: ReplyRequest):
    message = str(body.message or "").strip()
    if not body.conversation_id or not message:
        raise HTTPException(status_code=400, detail="conversation_id and message are required")

    with LOCK:
        state = CONV.get(body.conversation_id)
        if not state:
            # Unknown conversation: do not invent an active campaign or context.
            return {"action": "end", "rationale": "No active conversation exists for this conversation_id."}
        if state.get("status") == "ended":
            return {"action": "end", "rationale": "This conversation has already ended."}

        state["turns"].append({"from": body.from_role, "message": message,
                               "received_at": body.received_at, "turn_number": body.turn_number})
        recipient = state["recipient"]
        intent = classify_reply(message)

        if intent == "auto":
            AUTO_N[recipient] = AUTO_N.get(recipient, 0) + 1
            if AUTO_N[recipient] >= 2:
                state["status"] = "ended"
                return {"action": "end", "rationale": "Repeated WhatsApp Business auto-reply detected; exiting without consuming more turns."}
            return {"action": "wait", "wait_seconds": 3600,
                    "rationale": "Canned WhatsApp auto-reply detected; no human intent inferred, so Vera backs off."}

        AUTO_N[recipient] = 0

        if intent == "stop":
            # Opt-out applies to the person who said STOP. A customer's opt-out
            # must never silence the merchant's own Vera conversation.
            MUTED.add(str(recipient))
            state["status"] = "ended"
            return {"action": "end", "rationale": "Opt-out request honored; this recipient has been muted."}

        if intent == "no":
            state["status"] = "ended"
            return {"action": "end", "rationale": "Recipient declined; gracefully ending this conversation."}

        if intent == "busy":
            return {"action": "wait", "wait_seconds": 1800,
                    "rationale": "Recipient asked to defer; backing off for 30 minutes."}

        if intent == "hostile":
            return {"action": "send",
                    "body": "I’m here to help with your business priorities. We can keep this focused on the Vera task whenever you’re ready.",
                    "cta": "open_ended",
                    "rationale": "Acknowledged hostility calmly and redirected to the current business task."}

        if intent == "yes":
            state["accepted"] = True
            state["qualifying_turns"] = state.get("qualifying_turns", 0) + 1
            # Immediately hand off to the action implied by the original trigger.
            kind = str(state.get("kind") or "")
            next_step = {
                "research_digest": "I’ll prepare the abstract summary and a customer-ready WhatsApp draft.",
                "research_digest_release": "I’ll prepare the abstract summary and a customer-ready WhatsApp draft.",
                "perf_dip": "I’ll prepare the promotion using your live offer and the performance signal we discussed.",
                "renewal": "I’ll move to the renewal step using your current plan details.",
                "renewal_due": "I’ll move to the renewal step using your current plan details.",
                "festival": "I’ll prepare the festive post using your live offer.",
                "festival_upcoming": "I’ll prepare the festive post using your live offer.",
                "recall_due": "I’ll prepare the recall message and request appointment-slot availability.",
                "appointment_tomorrow": "I’ll prepare the appointment reminder details.",
                "review_theme_emerged": "I’ll draft the review replies and the quick improvement checklist.",
                "milestone_reached": "I’ll draft the short review request for recent customers.",
            }.get(kind, "I’ll prepare the next step based on the details we discussed.")
            state["last_action"] = "send"
            return {"action": "send", "body": next_step, "cta": "open_ended",
                    "rationale": "Clear affirmative intent detected; immediately handed off to the action instead of asking another qualifying question."}

        if intent == "empty":
            return {"action": "wait", "wait_seconds": 900,
                    "rationale": "Empty reply contains no actionable intent."}

        # Keep unrelated requests polite and on mission; do not hallucinate capabilities.
        state["qualifying_turns"] = state.get("qualifying_turns", 0) + 1
        if state["qualifying_turns"] >= 2:
            return {"action": "send",
                    "body": "I can help with the Vera task we started. Would you like me to proceed with that?",
                    "cta": "binary_yes_stop",
                    "rationale": "Redirected an unrelated question to the active Vera task without claiming unsupported capabilities."}
        return {"action": "send",
                "body": "Sure — I can help with the Vera task we started. What would you like me to clarify about that?",
                "cta": "open_ended",
                "rationale": "Asked one focused clarification while keeping the conversation on the original task."}


@app.post("/v1/teardown")
async def teardown():
    with LOCK:
        for scope in CTX:
            CTX[scope].clear()
        SENT.clear()
        SENT_TRG.clear()
        LAST_SENT.clear()
        CONV.clear()
        MUTED.clear()
        AUTO_N.clear()
    return {"status": "ok", "cleared": True}


@app.get("/")
async def root():
    return {"service": "Vera bot", "status": "ok", "docs": "/docs"}
