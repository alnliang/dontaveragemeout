"""Resumable runs: partial per-text results in <out>/partial, so a job can stop at a time budget and continue."""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np


class Partial:
    """Chunked store of per-text rows and vectors. A chunk counts only once its rows file exists (written last)."""

    def __init__(self, out, signature):
        self.dir = Path(out) / "partial"
        self.signature = json.loads(json.dumps(signature, sort_keys=True))
        meta = self.dir / "meta.json"
        if meta.exists():
            if json.loads(meta.read_text()) != self.signature:
                raise ValueError(f"{self.dir} was made by a different run (split, limit, probes or model changed); "
                                 "delete it or use --overwrite")
        else:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._write(meta, json.dumps(self.signature, indent=2))

    @staticmethod
    def _write(path, text):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def _chunks(self):
        return sorted(self.dir.glob("chunk_*.jsonl"))

    def done_ids(self):
        return {json.loads(line)["text_id"] for p in self._chunks() for line in p.read_text(encoding="utf-8").splitlines()}

    def append(self, rows, vectors):
        """rows: list of dicts with text_id; vectors: array [len(rows), d]. No-op for an empty list."""
        if not rows:
            return
        k = len(self._chunks())
        npy = self.dir / f"chunk_{k:05d}.npy"
        tmp = npy.with_name(npy.name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, np.asarray(vectors))
        os.replace(tmp, npy)
        self._write(self.dir / f"chunk_{k:05d}.jsonl",
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    def load(self, order):
        """Rows and stacked vectors for the text ids in `order`; every id must be present."""
        rows, vecs = {}, {}
        for p in self._chunks():
            chunk = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
            arr = np.load(p.with_suffix(".npy"))
            if len(arr) != len(chunk):
                raise ValueError(f"{p.name}: {len(chunk)} rows but {len(arr)} vectors")
            for r, v in zip(chunk, arr):
                rows[r["text_id"]], vecs[r["text_id"]] = r, v
        missing = [t for t in order if t not in rows]
        if missing:
            raise ValueError(f"{len(missing)} texts missing from partial results")
        return [rows[t] for t in order], np.stack([vecs[t] for t in order])

    def clear(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def _norm(signature):
    return json.loads(json.dumps(signature, sort_keys=True))


def is_complete(out, signature):
    """True if `out` holds a finished run made with this signature; ValueError if it is a different run."""
    marker = Path(out) / "complete.json"
    if not marker.exists():
        return False
    if json.loads(marker.read_text()) != _norm(signature):
        raise ValueError(f"{out} holds a finished run with different settings (smoke limit, split, model, probes, "
                         "prompts or inputs); use another --out or --overwrite")
    return True


def mark_complete(out, signature):
    """Written after every final output; its presence is what 'complete' means."""
    Partial._write(Path(out) / "complete.json", json.dumps(_norm(signature), indent=2))


def run_with_budget(items, partial, compute, time_budget, started, flush_every=25, label="texts"):
    """Compute `compute(text_id, text) -> (row, vector)` for items (list of (text_id, text)) not yet in `partial`.

    Flushes every `flush_every` texts and when `time_budget` seconds since `started` (time.monotonic) have passed.
    Returns True when every item is done. Prints `INCOMPLETE k/N` otherwise.
    """
    done = partial.done_ids()
    todo = [(t, x) for t, x in items if t not in done]
    n_done = len(items) - len(todo)
    rows, vecs = [], []

    def flush():
        partial.append(rows, np.stack(vecs) if vecs else None)
        rows.clear()
        vecs.clear()

    for t, x in todo:
        if time_budget is not None and time.monotonic() - started >= time_budget:
            flush()
            print(f"INCOMPLETE {n_done}/{len(items)} {label}", flush=True)
            return False
        row, vec = compute(t, x)
        rows.append(row)
        vecs.append(vec)
        n_done += 1
        if len(rows) >= flush_every:
            flush()
            print(f"Done {n_done}/{len(items)} {label}", flush=True)
    flush()
    return True


def check_cache_owned(cache, expected_text_ids, split, source, limit):
    """Before a resumed run rewrites `cache`: a non-empty cache must belong to this run (same split, source,
    smoke limit and text ids), else FileExistsError. A cache left by a kill mid-write has no manifest; its index
    must still match."""
    cache = Path(cache)
    if not cache.exists() or not any(cache.iterdir()):
        return
    manifest = cache / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        if (m.get("split"), m.get("source"), m.get("smoke_limit")) != (split, source, limit):
            raise FileExistsError(f"{cache} was written by another run ({m.get('split')}/{m.get('source')}/"
                                  f"limit {m.get('smoke_limit')}); use another --cache-dir or --overwrite")
    index = cache / "index.csv"
    if index.exists():
        import pandas as pd
        if list(pd.read_csv(index)["text_id"]) != list(expected_text_ids):
            raise FileExistsError(f"{cache} holds different texts than this run; use another --cache-dir or --overwrite")
