"""Sends the data-expansion requests to the Claude API, keeps a cache of answers, and enforces spending limits.

This belongs to the notes data expansion (silver notes from transcripts) and runs on a laptop only, never on CARC.
It estimates the cost of a batch of requests, refuses runs over the per-run or per-day cap, runs the requests, and
appends each answer to a file so the same request is never paid for twice. Input is a list of request dicts; output is
outputs/collection/responses/<alias>.jsonl and a spending ledger, outputs/collection/spend_ledger.jsonl.

Names:
    RESPONSES: the folder that holds the saved answers.
    LEDGER: the file that records each run's estimated cost.
    PER_RUN_USD: the most one run may cost, in US dollars.
    PER_DAY_USD: the most that may be submitted in one day, in US dollars.
    KEYS: the private file that holds the API key.
"""
import datetime
import json
import time
from pathlib import Path

from averagemeout.data import OUTPUTS

RESPONSES = OUTPUTS / "collection" / "responses"
LEDGER = OUTPUTS / "collection" / "spend_ledger.jsonl"
PER_RUN_USD, PER_DAY_USD = 25.0, 50.0   # Alan, 2026-11-13: API runs are approved automatically under these caps
KEYS = Path.home() / ".config" / "averagemeout" / "api_keys.env"


def load_responses(alias):
    """Takes:
        alias: the name of the response file (without .jsonl).
    Returns:
        A list of saved response rows; empty if the file does not exist.
    Purpose:
        Reads the cached answers for one run name.
    Variables:
        path: the response file path.
        line: one saved row as a JSON line.
    """
    path = RESPONSES / f"{alias}.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def pending(reqs, alias):
    """Takes:
        reqs: the request dicts, each with an id.
        alias: the name of the response file.
    Returns:
        The requests, one per id, that have no cached response yet.
    Purpose:
        Finds what still has to be sent.
    Variables:
        have: ids that already have a response.
        r: one request or response row.
    """
    have = {r["id"] for r in load_responses(alias)}
    return list({r["id"]: r for r in reqs if r["id"] not in have}.values())


def api_key():
    """Takes:
        Nothing.
    Returns:
        The API key as a string.
    Purpose:
        Reads the key from the private env file; it is never printed.
    Errors:
        Stops the run with SystemExit if the key line is missing from the file.
    Variables:
        line: one line of the key file.
    """
    for line in KEYS.read_text(encoding="utf-8").splitlines():
        if line.startswith("ANTHROPIC_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit(f"ANTHROPIC_API_KEY is missing from {KEYS}")


def params(req):
    """Takes:
        req: one request dict with model settings, system text, task, schema and an optional transcript.
    Returns:
        The keyword arguments for one Messages API call.
    Purpose:
        Builds the API call. A transcript, when present, is put first as a cached block that a narrator's requests share.
    Variables:
        m: the model settings of the request.
        content: the message blocks.
    """
    m = req["model"]
    content = [{"type": "text", "text": req["task"]}]
    if req.get("transcript"):
        content.insert(0, {"type": "text", "text": req["transcript"], "cache_control": {"type": "ephemeral"}})
    return dict(model=m["id"], max_tokens=m["max_tokens"], system=req["system"],
                messages=[{"role": "user", "content": content}],
                output_config={"effort": m["effort"], "format": {"type": "json_schema", "schema": req["schema"]}})


def record(req_id, msg, **extra):
    """Takes:
        req_id: the id of the request.
        msg: the API reply message.
        **extra: more fields to store in the row, such as the batch id.
    Returns:
        A dict row with the id, model, stop reason, token usage, reply text and the parsed JSON.
    Purpose:
        Packs a reply for saving; parsed is set only for complete JSON (not on a refusal or max_tokens).
    Errors:
        A JSON decoding error is caught on purpose and turned into parsed = None.
    Variables:
        text: the first text block of the reply.
        parsed: the decoded JSON, or None.
        b: one content block of the reply.
    """
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        parsed = json.loads(text) if msg.stop_reason == "end_turn" else None
    except json.JSONDecodeError:
        parsed = None
    return dict(id=req_id, model=msg.model, stop_reason=msg.stop_reason, usage=msg.usage.to_dict(), text=text,
                parsed=parsed, **extra)


def _stream(reqs, batch):
    """Takes:
        reqs: the request dicts to send.
        batch: True to use one half-price Message Batch, False to stream one call per request.
    Returns:
        A generator that yields one response row as each answer arrives.
    Purpose:
        Sends the requests and hands back the answers. In batch mode it waits, checking once a minute, until the
        batch ends, and prints any request that did not succeed.
    Variables:
        anthropic: the API library, imported here.
        client: the API client.
        req: one request.
        stream: the open streaming call.
        MessageCreateParamsNonStreaming: the library type for a batch call's parameters.
        Request: the library type for one batch request.
        job: the batch job.
        r: one request.
        res: one batch result.
    """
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


def estimate_usd(reqs, batch, chars_per_token=3.5, out_fraction=0.25):
    """Takes:
        reqs: the request dicts to price.
        batch: True if they will go as a half-price batch.
        chars_per_token: how many characters count as one token.
        out_fraction: the share of max_tokens assumed to be used as output.
    Returns:
        The estimated cost in US dollars, a little on the high side.
    Purpose:
        Prices a run before it is sent. Input tokens come from character counts, a transcript shared by several
        requests costs one cache write and then cache reads, and a batch is half price.
    Errors:
        Stops the run with SystemExit if a model has no price list.
    Variables:
        total: the running cost in US dollars.
        seen: transcripts already counted as written to the cache.
        r: one request.
        pr: the price list of the request's model.
        tr: the request's transcript text.
        rest: characters in the system text, task and schema.
        tok: tokens in those characters.
        tr_tok: tokens in the transcript.
        usd: this request's cost in micro-dollars.
    """
    total, seen = 0.0, set()
    for r in reqs:
        pr = r["model"].get("usd_per_mtok")
        if not pr:
            raise SystemExit(f"no usd_per_mtok for model {r['model'].get('id')}: cannot estimate cost, so not submitting")
        tr = r.get("transcript") or ""
        rest = len(r["system"]) + len(r["task"]) + len(json.dumps(r["schema"]))
        tok = rest / chars_per_token
        tr_tok = len(tr) / chars_per_token
        usd = tok * pr["input"] + r["model"]["max_tokens"] * out_fraction * pr["output"]
        usd += tr_tok * (pr["cache_read"] if tr in seen else pr["cache_write"])
        seen.add(tr)
        total += usd / 1e6
    return total / 2 if batch else total


def check_budget(reqs, alias, batch):
    """Takes:
        reqs: the request dicts to send.
        alias: the run name, recorded in the ledger.
        batch: True if they will go as a batch.
    Returns:
        Nothing.
    Purpose:
        Refuses a run whose estimate is over PER_RUN_USD, or that would take today's submitted total over
        PER_DAY_USD. The estimate is written to the ledger before anything is sent.
    Errors:
        Stops the run with SystemExit when either cap would be passed.
    Variables:
        est: the estimated cost of this run.
        today: today's date as text.
        spent: the total already submitted today.
        r: one ledger row.
        f: the open ledger file.
    """
    est = estimate_usd(reqs, batch)
    today = datetime.date.today().isoformat()
    spent = 0.0
    if LEDGER.exists():
        spent = sum(r["est_usd"] for r in map(json.loads, LEDGER.read_text().splitlines()) if r["date"] == today)
    print(f"estimated cost before submit: ${est:.2f} (cap ${PER_RUN_USD:.0f} per run; ${spent:.2f} of ${PER_DAY_USD:.0f} used today)")
    if est > PER_RUN_USD:
        raise SystemExit(f"estimate ${est:.2f} is over the ${PER_RUN_USD:.0f} per-run cap; not submitting (needs Alan)")
    if spent + est > PER_DAY_USD:
        raise SystemExit(f"estimate ${est:.2f} plus ${spent:.2f} already submitted today is over the ${PER_DAY_USD:.0f} daily cap; not submitting")
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(date=today, alias=alias, n=len(reqs), batch=bool(batch), est_usd=round(est, 2))) + "\n")


def run_api(reqs, alias, batch=False):
    """Takes:
        reqs: the request dicts to send.
        alias: the run name, used for the response file.
        batch: True to use one half-price Message Batch instead of one streamed call each.
    Returns:
        The list of new response rows.
    Purpose:
        Runs the requests and appends each response to outputs/collection/responses/<alias>.jsonl as it arrives.
        Runs over the budget caps are refused by check_budget.
    Variables:
        new: the new rows collected so far.
        f: the open response file.
        row: one response row.
    """
    if reqs:
        check_budget(reqs, alias, batch)
    RESPONSES.mkdir(parents=True, exist_ok=True)
    new = []
    with (RESPONSES / f"{alias}.jsonl").open("a", encoding="utf-8") as f:
        for row in _stream(reqs, batch):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            new.append(row)
    return new


def cost(rows, prices):
    """Takes:
        rows: saved response rows with token usage.
        prices: price per million tokens for input, cache write, cache read and output.
    Returns:
        The estimated cost in US dollars.
    Purpose:
        Prices finished responses from their token counts; batch rows are half price.
    Variables:
        total: the running cost.
        r: one response row.
        u: the token usage of that row.
        usd: that row's cost before the batch discount.
    """
    total = 0.0
    for r in rows:
        u = r["usage"]
        usd = (u["input_tokens"] * prices["input"] + (u.get("cache_creation_input_tokens") or 0) * prices["cache_write"]
               + (u.get("cache_read_input_tokens") or 0) * prices["cache_read"] + u["output_tokens"] * prices["output"]) / 1e6
        total += usd / 2 if r.get("batch") else usd
    return total
