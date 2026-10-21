"""Model calls for the data-expansion scripts: a response cache keyed by request id, and the API runner (laptop only)."""
import json
import time
from pathlib import Path

from averagemeout.data import OUTPUTS

RESPONSES = OUTPUTS / "collection" / "responses"
KEYS = Path.home() / ".config" / "averagemeout" / "api_keys.env"


def load_responses(alias):
    path = RESPONSES / f"{alias}.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def pending(reqs, alias):
    """Requests (deduplicated by id) with no cached response yet."""
    have = {r["id"] for r in load_responses(alias)}
    return list({r["id"]: r for r in reqs if r["id"] not in have}.values())


def api_key():
    """The key from the private env file; never printed."""
    for line in KEYS.read_text(encoding="utf-8").splitlines():
        if line.startswith("ANTHROPIC_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit(f"ANTHROPIC_API_KEY is missing from {KEYS}")


def params(req):
    """Messages API parameters. A transcript, when present, is a cached block shared by a narrator's requests."""
    m = req["model"]
    content = [{"type": "text", "text": req["task"]}]
    if req.get("transcript"):
        content.insert(0, {"type": "text", "text": req["transcript"], "cache_control": {"type": "ephemeral"}})
    return dict(model=m["id"], max_tokens=m["max_tokens"], system=req["system"],
                messages=[{"role": "user", "content": content}],
                output_config={"effort": m["effort"], "format": {"type": "json_schema", "schema": req["schema"]}})


def record(req_id, msg, **extra):
    """A response row; `parsed` is set only for complete JSON (not on refusal or max_tokens)."""
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        parsed = json.loads(text) if msg.stop_reason == "end_turn" else None
    except json.JSONDecodeError:
        parsed = None
    return dict(id=req_id, model=msg.model, stop_reason=msg.stop_reason, usage=msg.usage.to_dict(), text=text,
                parsed=parsed, **extra)


def _stream(reqs, batch):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key())
    if not batch:
        for req in reqs:
            with client.messages.stream(**params(req)) as stream:
                yield record(req["id"], stream.get_final_message(), batch=None)
        return
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    job = client.messages.batches.create(requests=[
        Request(custom_id=r["id"], params=MessageCreateParamsNonStreaming(**params(r))) for r in reqs])
    print(f"batch {job.id}: {len(reqs)} requests")
    while (job := client.messages.batches.retrieve(job.id)).processing_status != "ended":
        time.sleep(60)
    for res in client.messages.batches.results(job.id):  # any order: keyed by custom_id
        if res.result.type == "succeeded":
            yield record(res.custom_id, res.result.message, batch=job.id)
        else:
            print(f"  {res.custom_id}: {res.result.type}")


def run_api(reqs, alias, batch=False):
    """Run requests through the API (one streamed call each, or one half-price Message Batch), appending each
    response to outputs/collection/responses/<alias>.jsonl as it arrives. Returns the new rows."""
    RESPONSES.mkdir(parents=True, exist_ok=True)
    new = []
    with (RESPONSES / f"{alias}.jsonl").open("a", encoding="utf-8") as f:
        for row in _stream(reqs, batch):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            new.append(row)
    return new


def cost(rows, prices):
    """Estimated USD from token usage; batch rows are half price."""
    total = 0.0
    for r in rows:
        u = r["usage"]
        usd = (u["input_tokens"] * prices["input"] + (u.get("cache_creation_input_tokens") or 0) * prices["cache_write"]
               + (u.get("cache_read_input_tokens") or 0) * prices["cache_read"] + u["output_tokens"] * prices["output"]) / 1e6
        total += usd / 2 if r.get("batch") else usd
    return total
