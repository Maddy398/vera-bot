# Vera message engine

Deterministic, rule-based `compose(category, merchant, trigger, customer?)` behind `/v1/context`, `/v1/tick`, `/v1/reply`, `/v1/healthz` and `/v1/metadata`. No LLM at runtime.

- One composer per trigger kind, grounded in pushed context; placeholder triggers fall back to merchant, category and customer data.
- Skips expired or repeated triggers, muted recipients and customers without consent.
- Reply handling: opt-out, decline, auto-reply, approval, off-topic and later/busy.

Tradeoffs: rules read less fluently than an LLM. Consent is checked for a non-empty scope and `reminder_opt_in`, not matched per message type. State is in memory, so run one worker and do not restart during evaluation.

Run: `pip install -r requirements.txt && uvicorn app:app --port 8080`
