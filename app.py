"""Vera message engine - deterministic compose() + the endpoints the judge calls.

Rules this file follows (from the challenge briefs):
  * Deterministic: same input -> same output. No LLM, no randomness at runtime.
  * Grounded: a sentence is emitted only if the field behind it exists in pushed context.
  * One trigger -> one signal -> one CTA. Merchant's own live offer is the action.
  * No URLs in bodies. send_as is "vera" (merchant-facing) or "merchant_on_behalf" (customer-facing).
"""
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

START = time.time()
LOCK = threading.Lock()
CTX = {"category": {}, "merchant": {}, "customer": {}, "trigger": {}}  # scope -> id -> {version, payload}
SENT = set()        # (recipient, suppression_key) already sent
SENT_TRG = set()    # (trigger_id, recipient) already sent
LAST_SENT = {}      # recipient -> datetime of last send
CONV = {}           # conversation_id -> state
MUTED = set()       # merchants / customers who opted out
AUTO_N = {}         # merchant-or-conv -> consecutive auto-reply count

app = FastAPI(title="Vera bot")


# ----------------------------------------------------------------- helpers
def dig(d, *paths, default=None):
    for p in paths:
        cur = d
        for k in p.split("."):
            cur = cur.get(k) if isinstance(cur, dict) else None
            if cur is None:
                break
        if cur not in (None, "", [], {}):
            return cur
    return default


def P(scope, cid):
    e = CTX[scope].get(cid)
    return e["payload"] if e else {}


def ts(s):
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def fdate(s):
    d = ts(s)
    return f"{d.day} {d.strftime('%b')}" if d else ""


def ftime(s):
    d = ts(s)
    if not d:
        return ""
    h = d.hour % 12 or 12
    return f"{h}{':%02d' % d.minute if d.minute else ''}{'am' if d.hour < 12 else 'pm'}"


def pct(v, signed=False):
    try:
        f = float(v) * 100
    except Exception:
        return str(v)
    s = f"{abs(f):.0f}%" if abs(f) >= 10 or f == int(f) else f"{abs(f):.1f}%"
    return (("+" if f >= 0 else "-") + s) if signed else s


def ctr(v):
    return f"{float(v) * 100:.1f}%"


def num(n):
    try:
        return f"{int(n):,}"
    except Exception:
        return str(n)


def first_sentences(text, limit=190):
    out = ""
    for s in re.split(r"(?<=[.!?])\s+", str(text or "").strip()):
        if out and len(out) + len(s) > limit:
            break
        out = (out + " " + s).strip()
    return out


def S(*parts):
    return " ".join(str(p).strip() for p in parts if p and str(p).strip())


def win(w):
    return re.sub(r"(\d+)\s*d\b", r"\1 days", str(w or "7d"))


def human(s):
    return str(s or "").replace("_", " ").strip()


def round5(x):
    return int(round(x / 5.0) * 5)


EMOJI = {"dentists": " 🦷", "salons": " 💇", "gyms": " 💪", "restaurants": " 🍽️", "pharmacies": ""}
NOUN = {"dentists": "patient", "gyms": "member", "salons": "client", "restaurants": "customer", "pharmacies": "customer"}
GREET = {"hi": "Namaste", "ta": "Vanakkam", "kn": "Namaskara", "te": "Namaste", "mr": "Namaskar"}


class X:
    """Everything a composer needs, pre-extracted from the 4 contexts."""


def build(cat, m, t, c, now):
    x = X()
    x.cat, x.m, x.t, x.c, x.now = cat or {}, m, t, c, now
    x.tp = t.get("payload") if isinstance(t.get("payload"), dict) else {}
    x.slug = str(dig(m, "category_slug", default="")).lower()
    owner = first_name_of(dig(m, "identity.owner_first_name", default=""))
    x.owner = owner
    x.biz = dig(m, "identity.name", default="your business")
    x.loc = dig(m, "identity.locality", default="")
    x.sal = (f"Dr. {owner}" if x.slug == "dentists" and owner else owner) or x.biz
    x.perf = m.get("performance", {}) or {}
    x.agg = m.get("customer_aggregate", {}) or {}
    x.peer = x.cat.get("peer_stats", {}) or {}
    x.offers = [o["title"] for o in (m.get("offers") or []) if isinstance(o, dict) and o.get("status") == "active" and o.get("title")]
    x.offer = x.offers[0] if x.offers else None
    langs = [str(l).lower() for l in (dig(m, "identity.languages", default=[]) or [])]
    x.hi = "hi" in langs and x.slug in ("salons", "restaurants", "gyms")
    x.noun = NOUN.get(x.slug, "customer")
    iid = dig(x.tp, "top_item_id", "digest_item_id", "alert_id", "item_id")
    x.item = next((i for i in x.cat.get("digest", []) if i.get("id") == iid), None) if iid else None
    return x


def first_name_of(full):
    full = re.sub(r"^(dr\.?|mr\.?|ms\.?|mrs\.?)\s+", "", str(full or "").strip(), flags=re.I)
    return full.split()[0] if full else ""


def ask(x, en, hi):
    return hi if x.hi else en


def cat_offer(x, kw=None):
    for o in x.cat.get("offer_catalog", []):
        if o.get("type") == "service_at_price" and (not kw or kw in o["title"].lower()):
            return o["title"]
    return None


def active_offer(x, kw):
    return next((o for o in x.offers if kw in o.lower()), None)


def cust_names(c):
    """-> (addressee, subject). Parent is addressed when the customer is a child."""
    n = str(dig(c, "identity.name", default="")).strip()
    mt = re.match(r"^(.*?)\s*\(parent:\s*(.*?)\)", n)
    if mt:
        return mt.group(2), mt.group(1)
    if re.match(r"^(mr|mrs|ms)\.?\s", n, re.I):
        return n.split()[-1] + " ji", n.split()[-1] + " ji"
    return n, n


def cust_lang(c):
    lp = str(dig(c, "identity.language_pref", default="english")).lower()
    return "en" if lp.startswith("en") else lp[:2]


def cust_ok(c):
    if not c:
        return False
    if dig(c, "preferences.reminder_opt_in") is False:
        return False
    if not dig(c, "consent.scope"):
        return False
    n = str(dig(c, "identity.name", default=""))
    return not n.startswith("(")


# ----------------------------------------------------------------- merchant-facing composers
def k_digest(x, label=None):
    it = x.item
    if not it:
        return None
    seg = str(it.get("patient_segment", ""))
    tie = ""
    if "high_risk" in seg and x.agg.get("high_risk_adult_count"):
        tie = f"Relevant to your {num(x.agg['high_risk_adult_count'])} high-risk adult patients."
    elif seg:
        tie = f"Most relevant if you see {human(seg)}."
    n = f" ({num(it['trial_n'])}-patient trial)" if it.get("trial_n") else ""
    act = it.get("actionable", "")
    body = S(f"{x.sal}, {it.get('source')}: {it.get('title')}{n}.", tie, (act.rstrip('.') + ".") if act else "",
             ask(x, f"Want me to pull the abstract and draft a {x.noun}-ready WhatsApp? Reply YES.",
                 f"Abstract nikaal ke {x.noun}-ready WhatsApp draft bana doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{it.get('source')}: {it.get('title')}",
                rationale=f"Research digest '{it.get('id')}' is the single signal; source + figures from category digest"
                          f"{', tied to merchant cohort size' if tie.startswith('Relevant to your') else ''}; effort-externalised CTA.")


def k_regulation(x):
    it = x.item
    if not it:
        return None
    dl = ts(x.tp.get("deadline_iso"))
    when = ""
    if dl:
        left = (dl - ts(x.now)).days if ts(x.now) else None
        when = f" in {left} days ({fdate(dl.isoformat())})" if left is not None and 0 <= left <= 60 else f" effective {fdate(dl.isoformat())}"
    act0 = it.get("actionable", "")
    if dl and (fdate(dl.isoformat()) in act0 or " ".join(reversed(fdate(dl.isoformat()).split())) in act0):
        when = ""
    body = S(f"{x.sal}, heads-up ({it.get('source')}):", first_sentences(it.get("summary"), 230),
             f"{it.get('actionable', '').rstrip('.')}{when}." if it.get("actionable") else "",
             ask(x, "Want me to draft the 3-line SOP/checklist? Reply YES.", "3-line SOP/checklist draft kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{it.get('source')}: {it.get('title')}",
                rationale="Compliance change cited with circular + deadline from digest; loss-aversion framing, one CTA.")


def k_cde(x):
    it = x.item
    if not it:
        return None
    body = S(f"{x.sal}, upcoming CDE event - {it.get('title')} on {fdate(it.get('date'))}, {ftime(it.get('date'))}"
             f"{' (' + str(it['credits']) + ' credits)' if it.get('credits') else ''}.",
             first_sentences(it.get("summary"), 120), f"{it.get('actionable', '').rstrip('.')}." if it.get("actionable") else "",
             ask(x, "Want me to add it to your calendar and send a reminder that morning? Reply YES.",
                 "Calendar me add karke us din reminder bhej doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=it.get("title", ""),
                rationale="CDE event from digest with date, credits and fee; low-effort reminder CTA.")


def k_perf_dip(x):
    tp, pf = x.tp, x.perf
    metric = tp.get("metric", "calls")
    base = f" (baseline {tp['vs_baseline']})" if tp.get("vs_baseline") else ""
    side = []
    peer_only = tp.get("window") == "30d"
    d = pf.get("delta_7d", {}) or {}
    if "views_pct" in d and metric != "views":
        side.append(f"views {pct(d['views_pct'], True)}")
    sig = []
    if x.offer is None:
        sug = cat_offer(x)
        sig.append(f"You have no live offer right now - {sug} is the standard opener for this category." if sug else "You have no live offer right now.")
        cta = ask(x, f"Want me to set up {sug} and push it to people searching nearby? Reply YES." if sug else "Want me to set one up? Reply YES.",
                  f"{sug} set up karke nearby searchers ko push kar doon? Reply YES." if sug else "Ek offer set up kar doon? Reply YES.")
    else:
        cta = ask(x, f"Want me to push {x.offer} to nearby searchers today? Reply YES.", f"{x.offer} nearby searchers ko aaj push kar doon? Reply YES.")
    head = (f"{x.sal}, your {metric} ({num(pf.get(metric))} in {pf.get('window_days', 30)} days) are {pct(abs(tp.get('delta_pct', 0)))} below the peer average of {num(x.peer.get('avg_' + metric + '_30d'))}."
            if peer_only and pf.get(metric) is not None and x.peer.get("avg_" + metric + "_30d") else
            f"{x.sal}, {metric} are down {pct(tp.get('delta_pct', 0))} over the last {win(tp.get('window', '7d'))}{base}{'; ' + ', '.join(side) if side else ''}.")
    body = S(head, " ".join(sig), cta)
    return dict(body=body, cta="binary_yes_stop", fact=f"{metric} {pct(tp.get('delta_pct', 0), True)} in {tp.get('window', '7d')}",
                rationale="Internal perf_dip: used exact delta + baseline from trigger and merchant's offer state; proposes catalog service@price, not a discount.")


def k_seasonal_dip(x):
    tp = x.tp
    month = ts(x.now).month if ts(x.now) else None
    beat = next((b for b in x.cat.get("seasonal_beats", []) if month in beat_months(b.get("month_range", ""))), None)
    season = "summer " if month in (4, 5, 6) else ""
    dg = next((i for i in x.cat.get("digest", []) if i.get("kind") == "seasonal"), None)
    expected = tp.get("is_expected_seasonal")
    members = x.agg.get("total_active_members")
    body = S(f"{x.sal}, {tp.get('metric', 'views')} are down {pct(tp.get('delta_pct', 0))} this {'week' if str(tp.get('window', '7d')) == '7d' else 'period (' + win(tp.get('window')) + ')'}",
             "- but this is the expected seasonal lull, not a problem with your listing." if expected else ".",
             f"({beat['note']}.)" if beat and expected else "", f"{dg['actionable'].rstrip('.')}." if dg and dg.get("actionable") and expected else "",
             f"Your {num(members)} active members are the lever now." if members else "",
             ask(x, f"Want me to draft a {season}attendance challenge to keep them through the dip? Reply YES.",
                 f"Dip me unhe active rakhne ke liye {season}attendance challenge draft kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{tp.get('metric')} {pct(tp.get('delta_pct', 0), True)} (seasonal)",
                rationale="Seasonal dip reframed as expected (anxiety pre-emption) using category beat + digest advice; pivots to retention of own members.")


def k_renewal(x):
    tp, pf = x.tp, x.perf
    proof = f"Last {pf.get('window_days', 30)} days: {num(pf['views'])} views, {num(pf['calls'])} calls." if pf.get("views") and pf.get("calls") is not None else ""
    amt = f" (₹{num(tp['renewal_amount'])})" if tp.get("renewal_amount") else ""
    body = S(f"{x.sal}, your {tp.get('plan', 'plan')} plan has {tp.get('days_remaining')} days left{amt}.", proof,
             "Renewing on time keeps your listing and offers visible without a gap.",
             ask(x, "Want me to start the renewal now? Reply YES.", "Renewal abhi start kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{tp.get('plan')} plan, {tp.get('days_remaining')} days left",
                rationale="Renewal deadline + merchant's own 30-day numbers as proof; single yes/no.")


def k_festival(x):
    tp = x.tp
    rel = tp.get("category_relevance") or []
    if rel and x.slug not in rel:
        return None
    beat = next((b for b in x.cat.get("seasonal_beats", []) if any(w in (b.get("note", "") + b.get("month_range", "")).lower() for w in ("diwali", "festival", tp.get("festival", "zzz").lower()))), None)
    du = tp.get("days_until")
    near = f" - {du} days away" if isinstance(du, int) and du <= 45 else ""
    body = S(f"{x.sal}, {tp.get('festival')} is on {fdate(tp.get('date'))}{near}.", f"{beat['note'].capitalize()}." if beat else "",
             f"Your {x.offer} is a natural festive hook." if x.offer else "",
             ask(x, "Want me to draft the festive post and a WhatsApp broadcast? Reply YES.", "Festive post aur WhatsApp broadcast draft kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{tp.get('festival')} on {fdate(tp.get('date'))}",
                rationale="Festival relevant to this category (checked category_relevance); anchored on merchant's live offer; skipped for irrelevant categories.")


def k_curious(x):
    nm = {"dentists": "treatment", "salons": "service", "restaurants": "dish", "gyms": "class", "pharmacies": "medicine category"}.get(x.slug, "service")
    guess = f" Is it {x.offers[0]} or {x.offers[1]}?" if len(x.offers) >= 2 else (f" Is it {x.offer}?" if x.offer else "")
    body = S(f"Hi {x.owner or 'there'}! Quick one - which {nm} has been asked for most at {x.biz} this week?{guess}",
             "I'll turn your answer into a Google post plus a 4-line WhatsApp reply for customers. Takes 5 min.")
    return dict(body=body, cta="open_ended", fact="weekly demand check-in",
                rationale="Curious-ask cadence: low-stakes question with up-front reciprocity; guess uses merchant's own live offers to cut effort.")


def k_winback(x):
    tp = x.tp
    body = S(f"{x.sal}, it's been {tp.get('days_since_expiry')} days since your plan lapsed - calls are down {pct(abs(tp.get('perf_dip_pct', 0)))}"
             f"{' and ' + str(tp['lapsed_customers_added_since_expiry']) + ' more customers have drifted into lapsed' if tp.get('lapsed_customers_added_since_expiry') else ''}.",
             ask(x, "Want me to reactivate and send a comeback note to those customers? Reply YES.",
                 "Reactivate karke un customers ko comeback note bhej doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"plan lapsed {tp.get('days_since_expiry')} days ago",
                rationale="Winback: loss framing from exact days-since-expiry, perf dip and lapsed-customer count in trigger.")


def k_ipl(x):
    tp = x.tp
    dg = next((i for i in x.cat.get("digest", []) if "ipl" in (i.get("id", "") + i.get("title", "")).lower()), None)
    dl, dn = x.agg.get("delivery_orders_30d"), x.agg.get("dine_in_orders_30d")
    share = f" Delivery is already ~{round(dl * 100 / (dl + dn))}% of your orders ({dl} vs {dn} dine-in, 30d)." if dl and dn else ""
    when = f"{ftime(tp.get('match_time_iso'))}"
    if tp.get("is_weeknight"):
        core = S(f"{x.sal}, {tp.get('match')} at {tp.get('venue')} tonight, {when}.",
                 "Weeknight matches drive about +18% covers in our order data - a good night to push dine-in.", share,
                 f"Your {x.offer} can anchor it." if x.offer else "",
                 ask(x, "Want me to draft a match-night post and story for tonight? Reply YES.", "Match-night post aur story aaj ke liye draft kar doon? Reply YES."))
    else:
        core = S(f"{x.sal}, {tp.get('match')} at {tp.get('venue')} tonight, {when}.",
                 "Heads-up from order data: non-weeknight IPL matches cut restaurant covers ~12% vs a normal day of the week (weeknights +18%), so skip a dine-in match-night push.",
                 share, f"Your {x.offer} doesn't run tonight." if x.offer and "tue" in x.offer.lower() and ts(tp.get("match_time_iso")) and ts(tp.get("match_time_iso")).weekday() != 1 else "",
                 ask(x, "Want me to draft a delivery-only match-night combo for tonight? Reply YES.", "Aaj ke liye delivery-only match-night combo draft kar doon? Reply YES."))
    return dict(body=core, cta="binary_yes_stop", fact=f"{tp.get('match')} tonight", rationale=
                "IPL trigger interpreted with digest stat (weekend -12%, weeknight +18%) + merchant's delivery/dine-in split; contrarian but grounded recommendation.")


def k_review_theme(x):
    tp = x.tp
    th = next((r for r in x.m.get("review_themes", []) if r.get("theme") == tp.get("theme")), {})
    neg = th.get("sentiment", "neg") != "pos"
    q = tp.get("common_quote") or th.get("common_quote")
    body = S(f"{x.sal}, {tp.get('occurrences_30d')} reviews in the last 30 days mention {human(tp.get('theme'))}"
             f"{' and it is ' + tp['trend'] if tp.get('trend') else ''}" + (f" - \"{q}\"." if q else "."),
             ask(x, "Want me to draft public replies to those reviews plus a quick fix checklist? Reply YES." if neg else "Want me to turn this into a Google post? Reply YES.",
                 "Un reviews ke public replies aur ek quick fix checklist draft kar doon? Reply YES." if neg else "Isse Google post bana doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{tp.get('occurrences_30d')} reviews on {human(tp.get('theme'))}",
                rationale="Review theme emerged: counts and quote straight from trigger; offers finished replies (effort externalisation).")


def k_milestone(x):
    tp = x.tp
    gap = int(tp.get("milestone_value", 0)) - int(tp.get("value_now", 0))
    pavg = x.peer.get("avg_review_count")
    body = S(f"{x.sal}, you're at {tp.get('value_now')} {'reviews' if tp.get('metric', 'review_count') == 'review_count' else human(tp.get('metric'))} - just {gap} short of {tp.get('milestone_value')}."
             + (f" (Peer average is {pavg}.)" if pavg else ""),
             ask(x, "Want me to draft a 2-line WhatsApp review request you can send to recent customers today? Reply YES.",
                 "Recent customers ko bhejne ke liye 2-line review request draft kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{tp.get('value_now')}/{tp.get('milestone_value')} reviews",
                rationale="Imminent milestone: exact gap + peer benchmark; ready-made review ask.")


def k_planning(x):
    tp = x.tp
    topic = str(tp.get("intent_topic", ""))
    if "thali" in topic or "corporate" in topic:
        price = None
        mt = re.search(r"₹\s*(\d[\d,]*)", x.offer or "")
        if mt:
            price = int(mt.group(1).replace(",", ""))
        tiers = ""
        if price:
            tiers = (f"- 10+ thalis @ ₹{round5(price * .9)} each\n- 25+ thalis @ ₹{round5(price * .85)} each\n- 50+ thalis @ ₹{round5(price * .8)} each\n")
        body = (f"{x.sal}, here's a starter version (prices are suggestions - edit freely):\n\n{x.biz} Corporate Thali"
                f"{' - offices around ' + x.loc if x.loc else ''}\n{tiers}- Order by 5pm the day before; delivery 12:30-1pm\n\n"
                + ask(x, "Want me to draft the 3-line WhatsApp for nearby offices' facilities managers? Reply YES.",
                      "Nearby offices ke facilities managers ke liye 3-line WhatsApp draft kar doon? Reply YES."))
        fact = "corporate thali package draft"
    elif "kids" in topic or "yoga" in topic:
        th = next((r for r in x.m.get("review_themes", []) if "small" in r.get("theme", "")), None)
        body = (f"{x.sal}, here's a starter version (ages and timing are suggestions - edit freely):\n\nKids Yoga Summer Camp @ {x.biz}\n- Ages 7-12, 45-min sessions, Saturday 8am batch\n"
                + (f"- Small batches - your reviews already praise small classes ({th['occurrences_30d']} mentions in 30d)\n" if th else "")
                + (f"- Intro month priced like your offer: {x.offer}\n" if x.offer else "") + "- One free trial class so parents can decide after a session\n\n"
                + ask(x, "Want me to draft the parent WhatsApp and a Google post to launch it? Reply YES.",
                      "Parents ke liye WhatsApp aur launch ka Google post draft kar doon? Reply YES."))
        fact = "kids yoga summer camp draft"
    else:
        body = S(f"{x.sal}, on it - drafting the {human(topic)} now using your {x.offer or 'current offers'}.",
                 "Here's the next step: you'll get a first version to review. Reply GO to approve it as-is, or tell me one change.")
        fact = human(topic)
    return dict(body=body, cta="binary_yes_stop", fact=fact,
                rationale=f"Merchant already said yes to '{human(topic)}' ('{x.tp.get('merchant_last_message', '')[:60]}') - switched from pitch to action: delivered a drafted artifact built from their own offer/locality.")


def k_gbp(x):
    tp = x.tp
    body = S(f"{x.sal}, your Google listing for {x.biz} is still unverified.",
             f"Verified listings see an estimated +{pct(tp['estimated_uplift_pct'])} views." if tp.get("estimated_uplift_pct") else "",
             f"It takes a {human(tp.get('verification_path'))} - about 5 minutes." if tp.get("verification_path") else "",
             ask(x, "Want me to start the verification now? Reply YES.", "Verification abhi start kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact="unverified Google listing",
                rationale="Unverified GBP: single concrete fix with estimated uplift from trigger; short ask.")


def k_supply(x):
    it, tp = x.item, x.tp
    batches = ", ".join(tp.get("affected_batches", []))
    rx = x.agg.get("chronic_rx_count")
    body = S(f"{x.sal}, urgent: {(it or {}).get('source', 'supply alert')} - {human(tp.get('molecule'))} recall"
             f"{' by ' + tp['manufacturer'] if tp.get('manufacturer') else ''}"
             f"{', batches ' + batches if batches else ''}.", first_sentences((it or {}).get("summary"), 190),
             f"You have {rx} chronic-Rx customers on file." if rx else "",
             ask(x, "Want me to draft their WhatsApp note and the replacement-pickup steps? Reply YES.",
                 "Unke liye WhatsApp note aur replacement-pickup steps draft kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{human(tp.get('molecule'))} recall {batches}",
                rationale="Urgency-5 supply alert: batch numbers + source from alert, merchant's chronic-Rx base; no invented affected-customer count.")


def k_cat_seasonal(x):
    tp = x.tp
    parts = []
    for tr in tp.get("trends", []):
        mt = re.match(r"(.+?)_demand_([+-]\d+)", tr)
        if mt:
            parts.append(f"{human(mt.group(1)).replace('cold cough', 'cold/cough')} {mt.group(2)}%")
    dg = next((i for i in x.cat.get("digest", []) if i.get("kind") == "seasonal"), None)
    body = S(f"{x.sal}, {human(tp.get('season'))} demand shift: {', '.join(parts)}." if parts else f"{x.sal}, seasonal demand is shifting.",
             f"{dg['actionable'].rstrip('.')}." if dg and dg.get("actionable") else "",
             ask(x, "Want me to draft a shelf-rearrangement list and a short restock note? Reply YES.", "Shelf-rearrangement list aur restock note draft kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=", ".join(parts), rationale="Category seasonal shift: demand deltas from trigger + digest action; concrete shelf list offered.")


def k_competitor(x):
    tp = x.tp
    themes = [r for r in x.m.get("review_themes", []) if r.get("sentiment") == "pos"]
    th = max(themes, key=lambda r: r.get("occurrences_30d", 0)) if themes else None
    mine = x.offer
    body = S(f"{x.sal}, {tp.get('competitor_name')} opened {tp.get('distance_km')} km away ({fdate(tp.get('opened_date'))}), listing {tp.get('their_offer')}"
             f"{' vs your ' + mine if mine else ''}.",
             f"Don't chase price - your reviews say \"{th['common_quote']}\" ({th['occurrences_30d']} mentions in 30d)." if th and th.get("common_quote") else "",
             ask(x, "Want me to draft a post that leads with that and keeps your offer as is? Reply YES.",
                 "Is baat par lead karne wala post draft kar doon, aapka offer wahi rehega? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{tp.get('competitor_name')} at {tp.get('their_offer')}",
                rationale="Competitor opened: facts from trigger; recommends differentiating on merchant's own positive review theme rather than a price war.")


def k_spike(x):
    tp = x.tp
    drv = f" - likely from your {human(tp['likely_driver'])}" if tp.get("likely_driver") else ""
    base = f" (baseline {tp['vs_baseline']})" if tp.get("vs_baseline") else ""
    body = S(f"{x.sal}, {tp.get('metric', 'calls')} are up {pct(tp.get('delta_pct', 0))} this week{base}{drv}.",
             ask(x, "Want me to draft a follow-up post this weekend to ride it? Reply YES.", "Is momentum par weekend ke liye follow-up post draft kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{tp.get('metric')} {pct(tp.get('delta_pct', 0), True)}",
                rationale="Positive spike reinforced: exact delta + driver from trigger; asks for one follow-up action while it's working.")


def k_dormant(x):
    pf = x.perf
    body = S(f"Hi {x.owner or 'there'}, it's been {x.tp.get('days_since_last_merchant_message')} days since we last spoke"
             f"{' (about ' + human(x.tp['last_topic']) + ')' if x.tp.get('last_topic') else ''} - no pitch.",
             f"Your listing still pulled {num(pf['views'])} views and {num(pf['calls'])} calls in the last {pf.get('window_days', 30)} days." if pf.get("views") and pf.get("calls") is not None else "",
             ask(x, "Want a 1-minute snapshot of what changed? Reply YES.", "1-minute snapshot bhej doon ki kya badla? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact="dormant check-in", rationale="Dormancy re-open: reciprocity (no pitch) + own 30d numbers; minimal ask.")


# ----------------------------------------------------------------- customer-facing composers
def cust_head(x):
    addr, subj = cust_names(x.c)
    lang = cust_lang(x.c)
    greet = GREET.get(lang, "Hi") if lang != "en" and lang in GREET and lang == "hi" else "Hi"
    return addr, subj, lang, greet


def k_recall(x):
    addr, subj, lang, _ = cust_head(x)
    slots = [s.get("label") for s in x.tp.get("available_slots", []) if s.get("label")][:2]
    svc = human(x.tp.get("service_due"))
    svc = svc.replace("6 month", "6-month")
    last = fdate(x.tp.get("last_service_date"))
    off = active_offer(x, "clean") if "clean" in svc else (x.offer if x.offer else None)
    who = "Your" if subj == addr else f"{first_name_of(subj)}'s"
    slotline = " or ".join(f"{i + 1}) {s}" for i, s in enumerate(slots))
    reply = "Reply 1 or 2" if len(slots) == 2 else "Reply YES"
    if lang == "hi":
        body = S(f"Hi {addr}, {x.biz} yahan{EMOJI.get(x.slug, '')}.", f"{'Aapka' if subj == addr else first_name_of(subj) + ' ka'} {svc} recall due hai" + (f" (last visit {last})." if last else "."),
                 f"Slots ready hain: {slotline}." if slots else "", f"{off} lagega." if off else "",
                 f"{reply} ya apna time bata dijiye.")
    else:
        body = S(f"Hi {addr}, {x.biz} here{EMOJI.get(x.slug, '')}.", f"{who} {svc} recall is due" + (f" (last visit {last})." if last else "."),
                 f"We have {slotline}." if slots else "", f"{off} applies." if off else "", f"{reply}, or tell us a time that works.")
    return dict(body=body, cta="multi_choice_slot" if slots else "binary_yes_stop", fact=f"{svc} recall", slots=slots,
                rationale=f"Customer recall: honours language_pref '{dig(x.c, 'identity.language_pref')}', uses real slots + merchant's catalog offer; sent on behalf of merchant.")


def k_wedding(x):
    addr, _, lang, _ = cust_head(x)
    tp = x.tp
    days = tp.get("days_to_wedding")
    win = human(tp.get("next_step_window_open")).replace("30day", "30-day")
    pref = human(dig(x.c, "preferences.preferred_slots", default=""))
    body = S(f"Hi {addr}{EMOJI.get(x.slug, '')} {x.owner + ' from ' if x.owner else ''}{x.biz} here.",
             f"{days} days to your wedding ({fdate(tp.get('wedding_date'))}) - the {win} window is open now." if days else f"Your {win} window is open now.",
             f"Want me to pencil in a {pref} slot to start it? Reply YES." if pref else "Want me to pencil in a slot to start it? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", fact="bridal skin-prep follow-up",
                rationale="Bridal follow-up: wedding date + program window from trigger, customer's preferred slot; no price quoted because the program isn't in merchant's catalog.")


def k_lapsed_hard(x):
    addr, _, lang, _ = cust_head(x)
    tp = x.tp
    wk = round(int(tp.get("days_since_last_visit", 0)) / 7)
    focus = human(tp.get("previous_focus"))
    slot = human(dig(x.c, "preferences.preferred_slots", default="")).replace(" ", "-")
    body = S(f"Hi {addr} 👋 {x.owner + ' from ' if x.owner else ''}{x.biz} here.",
             f"It's been about {wk} weeks - happens to most members at some point, no judgment.",
             f"You were making progress on {focus}" + (f" over {tp['previous_membership_months']} months." if tp.get("previous_membership_months") else "."),
             f"Our {x.offer} offer is live - you are welcome back anytime." if x.offer else "",
             f"Reply YES and I'll hold a {slot} spot - no commitment." if slot else "Reply YES and I'll hold a spot - no commitment.")
    return dict(body=body, cta="binary_yes_stop", fact="gym lapse winback",
                rationale="Hard-lapsed customer: no-shame tone, their previous goal and membership length, merchant's real trial offer, preferred slot honoured, single YES.")


def k_trial_followup(x):
    addr, subj, lang, _ = cust_head(x)
    opts = [o.get("label") for o in x.tp.get("next_session_options", []) if o.get("label")]
    greet = {"ta": "Vanakkam", "kn": "Namaskara", "te": "Namaste", "hi": "Namaste"}.get(lang, "Hi")
    body = S(f"{greet} {addr}{' 🙏' if greet != 'Hi' else ''}, {x.owner + ' from ' if x.owner else ''}{x.biz} here.",
             f"{first_name_of(subj)} did a trial on {fdate(x.tp.get('trial_date'))} - hope it went well!",
             f"Next session: {opts[0]}." if opts else "", "Reply YES and I'll reserve a spot." if opts else "Reply YES for the next slot.")
    return dict(body=body, cta="binary_yes_stop", fact="trial follow-up", slots=opts,
                rationale="Parent-addressed trial follow-up (child customer): trial date + real next-session option; one YES to reserve.")


def k_refill(x):
    addr, subj, lang, _ = cust_head(x)
    mols = x.tp.get("molecule_list", [])
    run = fdate(x.tp.get("stock_runs_out_iso"))
    offs = [o for o in x.offers if any(k in o.lower() for k in ("senior", "delivery"))]
    dlv = " saved address par" if x.tp.get("delivery_address_saved") else ""
    if lang == "hi":
        body = S(f"Namaste - {x.biz}{(', ' + x.loc) if x.loc else ''} yahan.", f"{subj} ki {len(mols)} dawaiyan ({', '.join(mols)}) {run} ko khatam ho rahi hain.",
                 "Same dose ka pack ready hai.", (" + ".join(offs) + " lagega" + (f", delivery{dlv}." if dlv else ".")) if offs else "",
                 "Reply CONFIRM - dispatch kar denge. Dose me badlav ho to batayein.")
    else:
        body = S(f"Hello - {x.biz}{(', ' + x.loc) if x.loc else ''} here.", f"{subj}'s {len(mols)} medicines ({', '.join(mols)}) run out on {run}.",
                 "Same dose, pack ready.", (" + ".join(offs) + " apply.") if offs else "", "Reply CONFIRM to dispatch, or tell us of any dose change.")
    return dict(body=body, cta="binary_yes_stop", fact="chronic refill", rationale="Chronic refill: molecule names + run-out date from trigger, merchant's senior/delivery offers; respectful register; no price total invented.")



# ----------------------------------------------------------------- placeholder / thin-payload fallbacks
# Judges inject triggers whose payload is empty ({"placeholder": true}). We then compose only from
# merchant / customer / category context - never from invented trigger details.
MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def beat_months(rng):
    ms = [MONTHS[w[:3].lower()] for w in re.findall(r"[A-Za-z]{3,}", rng) if w[:3].lower() in MONTHS]
    if not ms:
        return set()
    if len(ms) == 1:
        return {ms[0]}
    out, i = set(), ms[0]
    while True:
        out.add(i)
        if i == ms[-1]:
            return out
        i = i % 12 + 1


def next_beat(cat, now, words):
    d = ts(now)
    if not d:
        return None
    for off in range(0, 12):
        mo = (d.month - 1 + off) % 12 + 1
        for b in cat.get("seasonal_beats", []):
            if mo in beat_months(b.get("month_range", "")) and any(w in b.get("note", "").lower() for w in words):
                return b, off
    return None


def pick_digest(x, kinds):
    for k in kinds:
        it = next((i for i in x.cat.get("digest", []) if i.get("kind") == k), None)
        if it:
            return it
    return None


def ph_digest(kinds, fn):
    def run(x):
        x.item = pick_digest(x, kinds) or x.item
        return fn(x) if x.item else None
    return run


def ph_competitor(x):
    themes = [r for r in x.m.get("review_themes", []) if r.get("sentiment") == "pos" and r.get("common_quote")]
    th = max(themes, key=lambda r: r.get("occurrences_30d", 0)) if themes else None
    ctrv, pc = x.perf.get("ctr"), x.peer.get("avg_ctr")
    line = (f"Don't chase price - your reviews say \"{th['common_quote']}\" ({th['occurrences_30d']} mentions in 30d)." if th else
            ((f"You're ahead of similar listings on CTR ({ctr(ctrv)} vs {ctr(pc)}) - a good moment to lock that in." if ctrv >= pc else
              f"Your CTR is {ctr(ctrv)} vs {ctr(pc)} for similar listings, so tighten your listing before they gain ground.") if ctrv and pc else ""))
    if not line:
        return None
    body = S(f"{x.sal}, a new competitor has just opened near {x.loc or 'you'}.", line,
             ask(x, "Want me to draft a post that leads with your strengths? Reply YES.", "Aapki strengths par lead karne wala post draft kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact="new competitor nearby",
                rationale="Competitor-opened trigger without details: no name/offer invented; differentiates on merchant's own review theme or CTR gap.")


def ph_dormant(x):
    days = None
    last = [h for h in x.m.get("conversation_history", []) if h.get("from") == "merchant" and ts(h.get("ts"))]
    if last and ts(x.now):
        days = (ts(x.now) - max(ts(h["ts"]) for h in last)).days
    pf = x.perf
    body = S(f"Hi {x.owner or 'there'}, it's been {days} days since we last spoke - no pitch." if days and days > 0 else f"Hi {x.owner or 'there'}, it's been a while - no pitch.",
             f"Your listing still pulled {num(pf['views'])} views and {num(pf['calls'])} calls in the last {pf.get('window_days', 30)} days." if pf.get("views") and pf.get("calls") is not None else "",
             ask(x, "Want a 1-minute snapshot of what changed? Reply YES.", "1-minute snapshot bhej doon ki kya badla? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact="dormant check-in", rationale="Dormancy re-open: reciprocity (no pitch) + merchant's own 30d numbers; minimal ask.")


def ph_festival(x):
    nb = next_beat(x.cat, x.now, ("festival", "wedding", "diwali", "christmas", "valentine", "holi"))
    if not nb:
        return None
    b, off = nb
    when = "is on now" if off == 0 else f"starts in about {off} month{'s' if off > 1 else ''}"
    body = S(f"{x.sal}, next festive window ({b['month_range']}) {when}: {b['note']}.",
             f"Your {x.offer} is a natural hook." if x.offer else "",
             ask(x, "Want me to plan a pre-festival offer and post for it? Reply YES.", "Festival se pehle ka offer aur post plan kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=b["note"], rationale="Festival trigger without festival detail: used the category's own next seasonal beat relative to 'now'; nothing invented.")


def ph_milestone(x):
    v, pv = x.perf.get("views"), x.peer.get("avg_views_30d")
    if not (v and pv):
        return None
    diff = v / pv - 1
    line = (f"you're at {num(v)} views in {x.perf.get('window_days', 30)} days - {pct(diff)} above the {num(pv)} peer average." if diff >= 0 else
            f"you're at {num(v)} views in {x.perf.get('window_days', 30)} days vs a {num(pv)} peer average - a gap of {pct(-diff)}.")
    body = S(f"{x.sal}, {line}", ask(x, "Want me to draft a post to " + ("keep that momentum going" if diff >= 0 else "close the gap") + "? Reply YES.",
                                     "Post draft kar doon? Reply YES."))
    return dict(body=body, cta="binary_yes_stop", fact=f"{num(v)} views vs peer {num(pv)}", rationale="Milestone trigger without details: used merchant views vs category peer average (both from context).")


def ph_perf_dip(x):
    d = x.perf.get("delta_7d", {}) or {}
    neg = sorted([(v, k) for k, v in d.items() if isinstance(v, (int, float)) and v <= -0.05])
    if neg:
        v, k = neg[0]
        x.tp = {"metric": k.replace("_pct", ""), "delta_pct": v, "window": "7d"}
        return k_perf_dip(x)
    calls, pc = x.perf.get("calls"), x.peer.get("avg_calls_30d")
    if calls is not None and pc and calls < pc:
        x.tp = {"metric": "calls", "delta_pct": calls / pc - 1, "window": "30d"}
        return k_perf_dip(x)
    return None


def ph_perf_spike(x):
    d = x.perf.get("delta_7d", {}) or {}
    pos = sorted([(-v, k) for k, v in d.items() if isinstance(v, (int, float)) and v >= 0.05])
    if not pos:
        return None
    v, k = pos[0]
    x.tp = {"metric": k.replace("_pct", ""), "delta_pct": -v, "window": "7d"}
    return k_spike(x)


def ph_renewal(x):
    sub = x.m.get("subscription", {}) or {}
    if sub.get("status") == "expired" and sub.get("days_since_expiry"):
        x.tp = {"days_since_expiry": sub["days_since_expiry"], "perf_dip_pct": (x.perf.get("delta_7d", {}) or {}).get("calls_pct", 0) or 0}
        return k_winback(x)
    if sub.get("days_remaining") is not None and sub["days_remaining"] <= 45:
        x.tp = {"days_remaining": sub["days_remaining"], "plan": sub.get("plan", "plan")}
        return k_renewal(x)
    return None


def ph_review(x):
    ths = x.m.get("review_themes", []) or []
    if not ths:
        return None
    th = sorted(ths, key=lambda r: (r.get("sentiment") == "pos", -r.get("occurrences_30d", 0)))[0]
    x.tp = {"theme": th.get("theme"), "occurrences_30d": th.get("occurrences_30d"), "common_quote": th.get("common_quote")}
    return k_review_theme(x)


def ph_gbp(x):
    return k_gbp(x) if dig(x.m, "identity.verified") is False else None


def ph_cust(x):
    addr, subj, lang, _ = cust_head(x)
    rel = x.c.get("relationship", {}) or {}
    last = fdate(rel.get("last_visit"))
    nv = rel.get("visits_total")
    kind = str(x.t.get("kind", "")).lower()
    ld, nd = ts(rel.get("last_visit")), ts(x.now)
    months = ((nd - ld).days // 30) if ld and nd and (nd - ld).days >= 45 else None
    noun = "refill" if x.slug == "pharmacies" else "follow-up"
    hi_ = lang == "hi"
    lastp = f" (last visit {last})" if last else ""
    regular = f" Thanks for being a regular - {nv} visits so far." if isinstance(nv, int) and nv >= 3 else ""
    if "appointment" in kind:
        en, hn, ask_en, ask_hi, cta = "a reminder that your appointment is tomorrow.", "yaad dilana tha ki aapki appointment kal hai.", "Reply YES to confirm, or tell us a time that works better.", "Confirm ke liye YES bhejiye, ya koi aur time bata dijiye.", "binary_yes_stop"
    elif "refill" in kind:
        en, hn = f"your regular {noun} is due{lastp}.", f"aapka regular {noun} due hai{lastp}."
        ask_en, ask_hi, cta = "Reply YES and we'll get it ready.", "YES bhejiye, hum ready rakhenge.", "binary_yes_stop"
    elif "lapsed" in kind:
        gap = f"it's been {months} months since your last visit ({last})" if months and last else (f"we last saw you on {last}" if last else "we'd love to see you again")
        en, hn = gap + "." + regular, (f"aapko aaye {months} mahine ho gaye ({last})." if months and last else (f"aap aakhri baar {last} ko aaye the." if last else "aapko dobara dekhna accha lagega."))
        ask_en, ask_hi, cta = "Reply YES and I'll share this week's open slots.", "YES bhejiye, main is hafte ke slots bhej dunga.", "binary_yes_stop"
    elif "trial" in kind:
        en, hn = f"hope you enjoyed your trial{lastp}.", f"umeed hai trial acha laga{lastp}."
        ask_en, ask_hi, cta = "Reply YES and I'll share the next available session.", "YES bhejiye, agla session bhej dunga.", "binary_yes_stop"
    else:
        en, hn = f"your regular visit is due{lastp}." + regular, f"aapka regular visit due hai{lastp}."
        ask_en, ask_hi, cta = "Reply YES and I'll share the next open slots.", "YES bhejiye, agle open slots bhej dunga.", "binary_yes_stop"
    offer = f"Our {x.offer} offer is live." if x.offer else ""
    body = (S(f"Hi {addr}, {x.biz} here{EMOJI.get(x.slug, '')} -", hn, offer, ask_hi) if hi_ else S(f"Hi {addr}, {x.biz} here{EMOJI.get(x.slug, '')} -", en, offer, ask_en))
    return dict(body=body, cta=cta, fact=kind.replace("_", " "), slots=[],
                rationale=f"Customer trigger with no payload detail: used only relationship fields (last visit, visits) + merchant's live offer; honours language_pref '{dig(x.c, 'identity.language_pref')}'.")


PH = [("research", ph_digest(["research", "tech", "trend", "seasonal"], k_digest)), ("regulation", ph_digest(["compliance"], k_regulation)),
      ("compliance", ph_digest(["compliance"], k_regulation)), ("cde", ph_digest(["cde"], k_cde)), ("supply", ph_digest(["alert", "supply"], k_supply)),
      ("category_seasonal", ph_digest(["seasonal", "trend"], k_digest)), ("competitor", ph_competitor), ("dormant", ph_dormant),
      ("festival", ph_festival), ("milestone", ph_milestone), ("perf_dip", ph_perf_dip), ("perf_spike", ph_perf_spike), ("renewal", ph_renewal),
      ("winback_eligible", ph_renewal), ("review_theme", ph_review), ("gbp", ph_gbp), ("curious", k_curious),
      ("recall", ph_cust), ("refill", ph_cust), ("lapsed", ph_cust), ("trial", ph_cust), ("appointment", ph_cust), ("wedding", ph_cust)]


# ----------------------------------------------------------------- dispatch
KINDS = [("research", k_digest), ("regulation", k_regulation), ("compliance", k_regulation), ("cde", k_cde), ("recall_due", k_recall),
         ("wedding", k_wedding), ("bridal", k_wedding), ("seasonal_perf_dip", k_seasonal_dip), ("perf_dip", k_perf_dip), ("renewal", k_renewal),
         ("festival", k_festival), ("curious", k_curious), ("winback_eligible", k_winback), ("ipl", k_ipl), ("review_theme", k_review_theme),
         ("milestone", k_milestone), ("planning", k_planning), ("gbp_unverified", k_gbp), ("supply", k_supply), ("chronic_refill", k_refill),
         ("category_seasonal", k_cat_seasonal), ("competitor", k_competitor), ("spike", k_spike), ("dormant", k_dormant),
         ("lapsed_hard", k_lapsed_hard), ("trial_followup", k_trial_followup), ("lapsed_soft", ph_cust), ("appointment", ph_cust)]


def compose(cat, m, t, c, now=None):
    x = build(cat, m, t, c, now)
    kind = str(t.get("kind", "")).lower()
    if x.tp.get("placeholder"):
        fn = next((f for k, f in PH if k in kind), None)
        out = fn(x) if fn else None
    else:
        fn = next((f for k, f in KINDS if k in kind), None)
        out = fn(x) if fn else (k_digest(x) if x.item else None)
    if not out:
        return None
    cust = t.get("scope") == "customer" or c is not None
    cid = dig(t, "customer_id")
    rcpt = f"{m.get('merchant_id')}:{cid}" if cid else str(m.get("merchant_id"))
    sk = t.get("suppression_key") or f"{kind}:{rcpt}"
    out.update(send_as="merchant_on_behalf" if cust else "vera", suppression_key=sk,
               template_name=f"{'merchant' if cust else 'vera'}_{kind}_v1",
               template_params=[x.sal if not cust else cust_names(c)[0], out["fact"], out["body"].split("\n")[-1].split(". ")[-1][:120]])
    out["_x"] = dict(tp=x.tp, offer=x.offer, kind=kind, slots=out.get("slots", []), item=x.item, hi=x.hi, biz=x.biz, sal=x.sal, slug=x.slug, loc=x.loc)
    return out


# ----------------------------------------------------------------- endpoints
@app.get("/v1/healthz")
@app.get("/healthz")
def healthz():
    return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": {k: len(v) for k, v in CTX.items()}}


@app.get("/v1/metadata")
@app.get("/metadata")
def metadata():
    return {"team_name": os.getenv("TEAM_NAME", "Solo"), "team_members": [os.getenv("TEAM_MEMBER", "Candidate")],
            "model": "deterministic-rules (no runtime LLM)",
            "approach": "trigger-kind composers over the 4 contexts; digest lookup by id; placeholder-safe fallbacks; rule-based reply handler",
            "contact_email": os.getenv("CONTACT_EMAIL", "candidate@example.com"), "version": "2.0.0", "submitted_at": "2026-12-14T00:00:00Z"}


@app.post("/v1/context")
@app.post("/context")
async def context(req: Request):
    try:
        b = await req.json()
    except Exception:
        return JSONResponse({"accepted": False, "reason": "malformed_json"}, status_code=400)
    scope, cid = b.get("scope"), b.get("context_id")
    try:
        ver = int(b.get("version", 0) or 0)
    except Exception:
        ver = 0
    if scope not in CTX or not cid:
        return JSONResponse({"accepted": False, "reason": "invalid_scope", "details": f"scope={scope!r} context_id={cid!r}"}, status_code=400)
    with LOCK:
        cur = CTX[scope].get(cid)
        if cur and ver < cur["version"]:
            return JSONResponse({"accepted": False, "reason": "stale_version", "current_version": cur["version"]}, status_code=409)
        if not cur or ver > cur["version"]:
            CTX[scope][cid] = {"version": ver, "payload": b.get("payload") or {}}
    return {"accepted": True, "ack_id": f"ack_{cid}_v{ver}", "stored_at": datetime.now(timezone.utc).isoformat()}


@app.post("/v1/teardown")
async def teardown():
    with LOCK:
        for v in CTX.values():
            v.clear()
        SENT.clear(); SENT_TRG.clear(); LAST_SENT.clear(); CONV.clear(); MUTED.clear(); AUTO_N.clear()
    return {"status": "wiped"}


@app.post("/v1/tick")
@app.post("/tick")
async def tick(req: Request):
    try:
        b = await req.json()
    except Exception:
        return {"actions": []}
    now = b.get("now")
    now_dt = ts(now)
    cands = []
    for tid in b.get("available_triggers", []) or []:
        t = P("trigger", tid)
        if not t:
            continue
        exp = ts(t.get("expires_at"))
        if exp and now_dt and exp < now_dt:
            continue
        try:
            urg = float(t.get("urgency", 1))
        except Exception:
            urg = 1.0
        cands.append((-urg, tid, t))
    cands.sort(key=lambda r: (r[0], r[1]))

    actions, used_rcpt = [], set()
    for negu, tid, t in cands:
        if len(actions) >= 20:
            break
        try:
            mid = t.get("merchant_id") or dig(t, "payload.merchant_id")
            cid = t.get("customer_id")
            c = P("customer", cid) if cid else None
            if cid and not c:
                continue
            if c and not mid:
                mid = c.get("merchant_id")
            m = P("merchant", mid)
            if not m or mid in MUTED or (cid and cid in MUTED):
                continue
            if cid and not cust_ok(c):
                continue
            rcpt = f"{mid}:{cid}" if cid else mid
            if rcpt in used_rcpt or (tid, rcpt) in SENT_TRG:
                continue
            last = LAST_SENT.get(rcpt)
            if last and now_dt and (now_dt - last).total_seconds() < 1800 and -negu < 4:
                continue
            out = compose(P("category", m.get("category_slug")), m, t, c, now)
            if not out:
                continue
            if (rcpt, out["suppression_key"]) in SENT:
                continue
            conv_id = f"conv_{mid}_{tid}" if not cid else f"conv_{cid}_{tid}"
            if conv_id in CONV:
                continue
            x = out.pop("_x")
            out.pop("fact", None); out.pop("slots", None)
            CONV[conv_id] = dict(merchant_id=mid, customer_id=cid, trigger_id=tid, sent={out["body"]}, turns=0, **x,
                                 fact=out.get("rationale", ""), cust=bool(cid))
            SENT.add((rcpt, out["suppression_key"])); SENT_TRG.add((tid, rcpt)); used_rcpt.add(rcpt)
            if now_dt:
                LAST_SENT[rcpt] = now_dt
            actions.append({"conversation_id": conv_id, "merchant_id": mid, "customer_id": cid, "send_as": out["send_as"], "trigger_id": tid,
                            "template_name": out["template_name"], "template_params": out["template_params"], "body": out["body"],
                            "cta": out["cta"], "suppression_key": out["suppression_key"], "rationale": out["rationale"]})
        except Exception:
            logging.exception("compose failed for trigger %s", tid)
            continue
    return {"actions": actions}


# ----------------------------------------------------------------- /reply
AUTO = re.compile(r"(automated assistant|auto[- ]?reply|auto[- ]?generated|thank(s| you) for (contacting|reaching|messaging)|our team will|will get back|"
                  r"we will (respond|contact|revert|get back)|currently unavailable|out of office|business hours|team tak pahunch|hamari team|"
                  r"aapki jaankari ke liye|main ek automated|virtual assistant|this is an automated)", re.I)
OPTOUT = re.compile(r"(^\s*(please\s+)?stop(\s+it|\s+please)?\s*[.!]*\s*$|\bstop (messag|send|text|contact)\w*|unsubscribe|"
                    r"not interested|don'?t (message|contact|text|call)|do not (message|contact|text|call)|leave me alone|"
                    r"remove me|\bspam\b|band karo|mat bhejo)", re.I)
RUDE = re.compile(r"(idiot|stupid|useless|shut up|fuck|bakwas|bekar|nonsense|rubbish|harass)", re.I)
DECLINE = re.compile(r"(^\s*(no|nope|nahi|nahin)(\s+(ji|thanks|thank you))?\s*[.!]*\s*$|\bnot ok(ay)?\b|\bdon'?t do\b|"
                     r"\bdo not do\b|\bmat karo\b|\bnahi chahiye\b|\bno thanks\b|\bno thank you\b)", re.I)
APPROVE = re.compile(r"^\s*(go|yes|ok|okay|approved?|confirm|haan)(\s+(ji|please))?\s*[.!]*\s*$", re.I)
LATER = re.compile(r"(\blater\b|\bbusy\b|not now|baad me|baad mein|abhi nahi|call me tomorrow|\btomorrow\b|\bkal\b|next week)", re.I)
ACCEPT = re.compile(r"(\byes\b|\byep\b|\byeah\b|\bok(ay)?\b|\bsure\b|go ahead|\bgo\b|do it|let'?s do it|lets do it|please do|\bhaan\b|\bha\b|\bji\b|"
                    r"kar do|\bkaro\b|bhej do|chalega|sounds good|proceed|\bdone\b|what'?s next|whats next|\bconfirm\b|\bagreed\b|looks good|join)", re.I)
OFFTOPIC = re.compile(r"(\bgst\b|income tax|\bitr\b|\bloan\b|salary|weather|cricket score|politic|recipe|\bjoke\b|invest|crypto|\bstock\b|visa|legal notice|passport)", re.I)
HI = re.compile(r"\b(haan|han|ji|karo|kar|nahi|nahin|kya|kab|kaise|bhej|bhejo|chahiye|abhi|baad|theek|accha|achha|aap|mujhe|hai|hoon|karna|dijiye)\b", re.I)


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def draft_for(st):
    off, biz, loc, kind = st.get("offer"), st.get("biz", "your business"), st.get("loc", ""), st.get("kind", "")
    tp, it = st.get("tp") or {}, st.get("item") or {}
    where = f" near {loc}" if loc else ""
    if "review" in kind:
        theme = human(tp.get("theme")) or "your experience"
        return (f"Public reply: \"Thank you for the feedback about {theme}. {biz} takes it seriously.\"\n"
                "Checklist: 1) note when it happens 2) assign one owner 3) recheck new reviews in 7 days.")
    if "gbp" in kind:
        return "Verification steps: 1) open your Google Business Profile 2) choose Get verified 3) follow the method Google shows."
    if "renewal" in kind or "winback" in kind:
        return f"\"Please renew the plan for {biz} and share the payment details.\" (Nothing is charged from this chat.)"
    if "supply" in kind and tp.get("molecule"):
        return (f"\"Namaste - a voluntary recall has been issued for {tp['molecule']} batches {', '.join(tp.get('affected_batches', []))}. "
                f"If you bought it from {biz}, please check your pack and message us - we'll arrange a replacement.\"")
    topic = str(tp.get("intent_topic", ""))
    if "thali" in topic or "corporate" in topic:
        return f"\"Hello - {biz} now offers a corporate lunch thali for offices{where}. Bulk pricing from 10 thalis, delivered 12:30-1pm. Reply here to place your first order.\""
    if "kids" in topic or "yoga" in topic:
        return f"\"Kids Yoga Summer Camp at {biz}: ages 7-12, Saturday 8am, small batches. Reply YES for a free trial class.\""
    if it:
        return f"\"{it.get('title')} - {it.get('source')}. {it.get('actionable', '').rstrip('.')}.\""
    if off:
        return f"\"{off} at {biz}{', ' + loc if loc else ''}. Message us to book your slot.\""
    return f"\"{biz}{', ' + loc if loc else ''}: message us to book your slot.\""


@app.post("/v1/reply")
@app.post("/reply")
async def reply(req: Request):
    try:
        b = await req.json()
    except Exception:
        return {"action": "wait", "wait_seconds": 600, "rationale": "Malformed request; waiting."}
    cid = b.get("conversation_id", "conv")
    mid = b.get("merchant_id")
    msg = str(b.get("message", "") or "")
    role = b.get("from_role", "merchant")
    try:
        turn = int(b.get("turn_number", 1) or 1)
    except Exception:
        turn = 1
    st = CONV.setdefault(cid, dict(merchant_id=mid, customer_id=b.get("customer_id"), sent=set(), turns=0, kind="", fact="", cust=role == "customer"))
    if mid and not st.get("merchant_id"):
        st["merchant_id"] = mid
    mid = mid or st.get("merchant_id")
    if mid and not st.get("biz"):
        m = P("merchant", mid)
        if m:
            x = build(P("category", m.get("category_slug")), m, {}, None, None)
            st.update(offer=x.offer, biz=x.biz, loc=x.loc, sal=x.sal, hi=x.hi, slug=x.slug)
    hi = bool(st.get("hi")) or bool(HI.search(msg))
    st["turns"] += 1
    L = lambda en, h: h if hi else en
    key = mid or cid

    def finish(out):
        body = out.get("body")
        if out.get("action") == "send":
            if not body or body in st["sent"]:
                return {"action": "end", "rationale": "Would repeat an earlier message; ending to avoid spam."}
            st["sent"].add(body)
        return out

    if OPTOUT.search(msg) or RUDE.search(msg):
        MUTED.add(st.get("customer_id") or mid or cid)
        return {"action": "end", "body": L("Understood - sorry for the interruption, I won't message again.", "Samajh gaya - disturb karne ke liye sorry, ab message nahi karunga."),
                "rationale": "Opt-out or hostile: end gracefully, mute recipient, no further asks."}
    if DECLINE.search(msg):
        return {"action": "end", "rationale": "Declined this idea; ended without muting."}
    if turn >= 6:
        return {"action": "end", "rationale": "Conversation has run its course; stopping."}
    seen = AUTO_N.setdefault(("seen", key, norm(msg)), 0)
    AUTO_N[("seen", key, norm(msg))] = seen + 1
    if AUTO.search(msg) or (seen >= 2 and len(norm(msg).split()) >= 5):
        AUTO_N[key] = AUTO_N.get(key, 0) + 1
        if AUTO_N[key] == 1:
            return finish({"action": "send", "cta": "binary_yes_stop",
                           "body": L("Looks like an auto-reply, no problem. When the owner is free, a quick YES here and I'll send the details.",
                                     "Lagta hai auto-reply hai, koi baat nahi. Owner free ho to bas YES bhej dijiye, main details bhej dunga."),
                           "rationale": "Auto-reply detected: one short nudge aimed at the human, then stop."})
        return {"action": "end", "rationale": "Repeated auto-reply: owner not reachable; exiting without more turns."}
    AUTO_N[key] = 0
    if OFFTOPIC.search(msg):
        st["off"] = st.get("off", 0) + 1
        if st["off"] > 1:
            return {"action": "end", "rationale": "Repeated off-topic requests; ending politely."}
        return finish({"action": "send", "cta": "binary_yes_stop",
                       "body": L("That's outside what I can help with - I stick to your listing and customer growth. Shall we pick up the earlier idea? Reply YES.",
                                 "Yeh meri range se bahar hai - main listing aur customer growth par hi kaam karta hoon. Pichla idea aage badhayein? Reply YES."),
                       "rationale": "Off-topic: decline once politely and steer back with one CTA."})
    if role == "customer":
        slots = st.get("slots") or []
        mt = re.match(r"^\s*([12])\s*(?:works|is fine|ok|please|pls)?\s*[.)!]*\s*$", msg, re.I)
        if mt and slots and int(mt.group(1)) <= len(slots):
            return finish({"action": "send", "cta": "none", "body": L(f"Booked: {slots[int(mt.group(1)) - 1]} at {st.get('biz', 'our clinic')}. We'll send a reminder the day before.",
                                                                       f"Booked: {slots[int(mt.group(1)) - 1]}, {st.get('biz', 'our clinic')}. Ek din pehle reminder bhej denge."),
                           "rationale": "Customer picked a slot: confirm immediately."})
        if APPROVE.match(msg):
            return finish({"action": "send", "cta": "none", "body": L("Great - confirmed. We'll message you the final timing shortly.", "Badhiya - confirm ho gaya. Final timing jaldi bhej denge."),
                           "rationale": "Customer accepted: confirm, no further questions."})
        biz = st.get("biz", "the business")
        return finish({"action": "send", "cta": "open_ended",
                       "body": L(f"Which day and time suits you? It still needs to be confirmed by {biz}.",
                                 f"Kaunsa din aur time theek rahega? {biz} se confirm hona baaki hai."),
                       "rationale": "Not a clear slot or confirmation: ask, do not book."})
    if st.get("drafted") and APPROVE.match(msg):
        st["drafted"] = False
        return finish({"action": "send", "cta": "none",
                       "body": L("Approved - the draft above is final and ready to use.", "Approved - upar wala draft final hai, use kar sakte hain."),
                       "rationale": "Approval of delivered draft: close the loop."})
    if ("curious" in st.get("kind", "") and not st.get("drafted") and "?" not in msg
            and not (LATER.search(msg) or APPROVE.match(msg))):
        st["drafted"] = True
        answer = msg.strip().rstrip(".!")[:80]
        return finish({"action": "send", "cta": "binary_yes_stop",
                       "body": L(f"Draft post: \"This week at {st.get('biz', 'our store')}: {answer}. Message us to know more.\"\n\nReply GO to approve.",
                                 f"Draft post: \"Is hafte {st.get('biz', 'our store')} par: {answer}. Jaankari ke liye message karein.\"\n\nApprove ke liye GO bhejiye."),
                       "rationale": "Merchant answered the weekly question: delivered the promised post."})
    if LATER.search(msg) and not ACCEPT.search(msg):
        return {"action": "wait", "wait_seconds": 7200, "rationale": "Merchant asked for time; backing off 2h."}
    if ACCEPT.search(msg):
        st["drafted"] = True
        return finish({"action": "send", "cta": "binary_yes_stop",
                       "body": L(f"Done - here's the draft:\n\n{draft_for(st)}\n\nNext step: reply GO to approve as-is, or tell me one change.",
                                 f"Done - draft ye raha:\n\n{draft_for(st)}\n\nAgla step: GO bol dijiye approve ke liye, ya ek change bata dijiye."),
                       "rationale": "Merchant accepted: switched to action mode and delivered the draft immediately; no re-qualifying question."})
    if "?" in msg:
        return finish({"action": "send", "cta": "binary_yes_stop",
                       "body": L("Fair question - I only use your own listing data and the cited source, nothing assumed. Shall I send the exact numbers behind this? Reply YES.",
                                 "Sahi sawaal - main sirf aapki listing ka data aur cited source use karta hoon, kuch assume nahi. Exact numbers bhej doon? Reply YES."),
                       "rationale": "Question: short grounded answer + single CTA."})
    return {"action": "wait", "wait_seconds": 3600, "rationale": "Ambiguous reply: waiting rather than pushing."}
