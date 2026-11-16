"""Runs a pipeline's requests for an open model with vLLM (a fast local model server) on a CARC GPU node, for the notes data expansion (silver notes from transcripts).
It is started by jobs/collection_vllm.sbatch and handles pipelines P0 and P1 only.
Input: configs/expansion.yaml and the transcripts. Output: responses appended to outputs/collection/responses/<model>.jsonl, the cache the API runner uses.
After a sync, the laptop builds picks with run_collection.py picks and scores them with evaluate_collection.py."""
import argparse
import json

from averagemeout import collection as C
from averagemeout import llm
from averagemeout.data import load_config


def record(req_id, out, model_id):
    """Takes:
        req_id: the request id.
        out: the vLLM output for one request.
        model_id: the model id string.
    Returns:
        A response dict in the API runner's format: id, model, stop_reason, usage, text, parsed, batch.
    Purpose:
        Converts a vLLM output into a cache row. Output that stops early (finish_reason "length") is not parsed.
    Errors:
        A json.JSONDecodeError from the model text is caught and turned into parsed = None.
    Variables:
        gen: the first generated answer.
        stop: the stop reason, with "stop" renamed "end_turn".
        parsed: the answer as JSON, or None.
        usage: input and output token counts."""
    gen = out.outputs[0]
    stop = "end_turn" if gen.finish_reason == "stop" else gen.finish_reason
    try:
        parsed = json.loads(gen.text) if stop == "end_turn" else None
    except json.JSONDecodeError:
        parsed = None
    usage = dict(input_tokens=len(out.prompt_token_ids), output_tokens=len(gen.token_ids))
    return dict(id=req_id, model=model_id, stop_reason=stop, usage=usage, text=gen.text, parsed=parsed, batch=None)


def prompt_tokens(tok, chat, m):
    """Takes:
        tok: the model's tokenizer.
        chat: the list of chat messages.
        m: the model's config entry.
    Returns:
        The number of tokens in the chat as an int.
    Purpose:
        Counts tokens once the model's chat template is applied, as vLLM applies it.
    Variables:
        ids: the token ids, or a dict that holds them."""
    ids = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                  **(m.get("chat_template_kwargs") or {}))
    return len(ids["input_ids"] if hasattr(ids, "keys") else ids)


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Reads the command line, builds the pending requests and runs them in chunks of narrators, saving each chunk's answers before the next starts.
    Errors:
        Stops with SystemExit when the chosen model is not a vLLM model.
    Variables:
        ap: the argument parser.
        cfg: the expansion config.
        m: the chosen model's config entry.
        reqs: all requests.
        todo: requests with no cached answer.
        engine: the vLLM engine.
        tok: the tokenizer.
        names: the narrators that have pending requests.
        step: how many narrators per chunk.
        i: the start of a chunk in names.
        part: the requests of the chunk.
        chats: the chat messages of the chunk.
        c: one chat.
        room: the tokens left for the answer in each chat.
        r: one request.
        left: the room left for one request.
        keep: indexes of requests that have enough room.
        k: an index in keep.
        params: the sampling settings of each kept request.
        outs: the model outputs.
        f: the open cache file.
        out: one output.
        row: the cache row to write."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pipeline", choices=["P0", "P1"], required=True)
    ap.add_argument("--model", required=True, help="a vllm entry of models in configs/expansion.yaml")
    ap.add_argument("--narrators", nargs="+", default=["dev"], help="dev, test, or narrator names")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--gpus", type=int, help="GPUs to split the model across, if not the config's (e.g. 1 A100 80GB "
                                              "instead of 2 A40s); request ids and cached answers stay the same")
    ap.add_argument("--chunk", type=int, help="narrators per vLLM call; each call's answers are saved before the next "
                                              "starts, so a job that runs out of time keeps them")
    args = ap.parse_args()
    cfg = load_config("configs/expansion.yaml")
    m = cfg["models"][args.model]
    if m["provider"] != "vllm":
        raise SystemExit("API models run on the laptop: scripts/run_collection.py")
    reqs = C.pipeline_requests(cfg, args.pipeline, args.model, C.narrators(args.narrators), args.samples)
    todo = llm.pending(reqs, args.model)
    print(f"{len(reqs)} requests, {len(todo)} to run")
    if not todo:
        return
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    engine = LLM(model=m["id"], revision=m["revision"], tensor_parallel_size=args.gpus or m["gpus"],
                 max_model_len=m["max_model_len"], **m.get("engine", {}))
    tok = engine.get_tokenizer()
    names = list(dict.fromkeys(r["narrator"] for r in todo))
    step = args.chunk or len(names)
    llm.RESPONSES.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(names), step):
        part = [r for r in todo if r["narrator"] in names[i:i + step]]
        chats = [[{"role": "system", "content": r["system"]},
                  {"role": "user", "content": f"{r['transcript']}\n\n{r['task']}"}]
                 for r in part]  # the system prompt and transcript lead, so vLLM's prefix cache serves a narrator's groups
        # A long transcript leaves less room than max_tokens: cap the answer at the room left, or skip the request
        # (left pending) when under 2,048 tokens remain. Sampling settings are not part of the request id.
        room = [m["max_model_len"] - prompt_tokens(tok, c, m) - 16 for c in chats]
        for r, left in zip(part, room):
            if left < 2048:
                print(f"  skipped {r['id']} {r['narrator']} {r['group']}: only {left} tokens of room")
        keep = [k for k, left in enumerate(room) if left >= 2048]
        if not keep:
            continue
        params = [SamplingParams(max_tokens=min(m["max_tokens"], room[k]), seed=part[k]["sample"], **m["sampling"],
                                 structured_outputs=StructuredOutputsParams(json=part[k]["schema"])) for k in keep]
        outs = engine.chat([chats[k] for k in keep], params, chat_template_kwargs=m.get("chat_template_kwargs"))
        with (llm.RESPONSES / f"{args.model}.jsonl").open("a", encoding="utf-8") as f:
            for k, out in zip(keep, outs):
                r, row = part[k], record(part[k]["id"], out, m["id"])
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"  {r['id']} {r['narrator']} {r['group']} {row['stop_reason']} out={row['usage']['output_tokens']}"
                      f" parsed={row['parsed'] is not None}", flush=True)


if __name__ == "__main__":
    main()
