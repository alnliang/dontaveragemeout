"""Saves partial results of a long run so a job can stop at its time limit and a later job can continue.

This is shared code for the resumable model runs of Experiment 1 and Experiment 2, which run on CARC
in chunks shorter than the job limit. Finished texts are written under <out>/partial as chunk files, and a run is marked
complete only after all final outputs exist. Input is the list of texts and a run signature (the settings that must
match on resume); output is the chunk files, a complete.json marker, and the rows and vectors of all texts.
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np


class Partial:
    """Chunked store of per-text rows and vectors. A chunk counts only once its rows file exists (written last).

    dir: the folder <out>/partial that holds the chunks.
    signature: the run settings, saved in meta.json, that a resumed run must match.
    """

    def __init__(self, out, signature):
        """Takes:
            out: the run's output folder.
            signature: the run settings that a resume must match.
        Returns:
            Nothing.
        Purpose:
            Opens the partial store, or creates it and records the signature.
        Errors:
            Raises ValueError if the folder was made by a run with a different signature.
        Variables:
            meta: the path of the saved signature file.
        """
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
        """Takes:
            path: the file to write.
            text: the text to put in it.
        Returns:
            Nothing.
        Purpose:
            Writes through a temporary file and renames it, so a killed job never leaves a half-written file.
        Variables:
            tmp: the temporary file path.
        """
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def _chunks(self):
        """Takes:
            Nothing.
        Returns:
            The sorted list of chunk row files.
        Purpose:
            Lists the chunks saved so far.
        """
        return sorted(self.dir.glob("chunk_*.jsonl"))

    def done_ids(self):
        """Takes:
            Nothing.
        Returns:
            The set of text ids that already have saved rows.
        Purpose:
            Tells a resumed run which texts it can skip.
        Variables:
            p: a chunk row file.
            line: one saved row as a JSON line.
        """
        return {json.loads(line)["text_id"] for p in self._chunks() for line in p.read_text(encoding="utf-8").splitlines()}

    def append(self, rows, vectors):
        """Takes:
            rows: list of dicts, each with a text_id.
            vectors: array of shape [len(rows), d], one vector per row.
        Returns:
            Nothing.
        Purpose:
            Saves one new chunk, writing the vectors first and the rows last. Does nothing for an empty list.
        Variables:
            k: the number of the new chunk.
            npy: the vectors file path.
            tmp: its temporary file path.
            f: the open temporary file.
            r: one row.
        """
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
        """Takes:
            order: the text ids to load, in the wanted order.
        Returns:
            A pair (list of rows, array of vectors) in that order.
        Purpose:
            Reads all chunks and returns the results for the given ids.
        Errors:
            Raises ValueError if a chunk has a different number of rows and vectors, or if any id is missing.
        Variables:
            rows: text id to saved row.
            vecs: text id to saved vector.
            p: a chunk row file.
            chunk: the rows of one chunk.
            arr: the vectors of one chunk.
            r: one row.
            v: its vector.
            missing: ids in order that have no result.
            t: a text id.
        """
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
        """Takes:
            Nothing.
        Returns:
            Nothing.
        Purpose:
            Deletes the whole partial folder.
        """
        shutil.rmtree(self.dir, ignore_errors=True)


def _norm(signature):
    """Takes:
        signature: the run settings.
    Returns:
        The settings after a JSON round trip with sorted keys, so two signatures compare equal when they match.
    Purpose:
        Puts a signature in a form that compares reliably with the saved one.
    """
    return json.loads(json.dumps(signature, sort_keys=True))


def is_complete(out, signature):
    """Takes:
        out: the run's output folder.
        signature: the current run settings.
    Returns:
        True if the folder holds a finished run with this signature, False if there is no finished run.
    Purpose:
        Lets a job exit at once when its run is already complete.
    Errors:
        Raises ValueError if a finished run exists but was made with different settings.
    Variables:
        marker: the path of the complete.json file.
    """
    marker = Path(out) / "complete.json"
    if not marker.exists():
        return False
    if json.loads(marker.read_text()) != _norm(signature):
        raise ValueError(f"{out} holds a finished run with different settings (smoke limit, split, model, probes, "
                         "prompts or inputs); use another --out or --overwrite")
    return True


def mark_complete(out, signature):
    """Takes:
        out: the run's output folder.
        signature: the run settings to record.
    Returns:
        Nothing.
    Purpose:
        Writes the complete marker after every final output; its presence is what "complete" means.
    """
    Partial._write(Path(out) / "complete.json", json.dumps(_norm(signature), indent=2))


def run_with_budget(items, partial, compute, time_budget, started, flush_every=25, label="texts"):
    """Takes:
        items: list of (text_id, text) to process.
        partial: the Partial store that holds finished results.
        compute: function (text_id, text) that returns (row, vector).
        time_budget: seconds allowed since started, or None for no limit.
        started: the time.monotonic value when the job began.
        flush_every: how many texts to compute before saving a chunk.
        label: the word used in progress messages.
    Returns:
        True when every item is done, False if the run stopped at the time budget.
    Purpose:
        Computes the texts that are not yet saved, saving every few texts and at the time limit, and prints
        "INCOMPLETE k/N" when it stops early.
    Variables:
        done: ids already saved.
        todo: items still to compute.
        n_done: how many items are done so far.
        rows: unsaved rows.
        vecs: unsaved vectors.
        t: a text id.
        x: its text.
        row: the computed row for one text.
        vec: its computed vector.
    """
    done = partial.done_ids()
    todo = [(t, x) for t, x in items if t not in done]
    n_done = len(items) - len(todo)
    rows, vecs = [], []

    def flush():
        """Takes:
            Nothing.
        Returns:
            Nothing.
        Purpose:
            Saves the unsaved rows and vectors as a chunk and empties both lists.
        """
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
    """Takes:
        cache: the activation cache folder.
        expected_text_ids: the text ids this run will write.
        split: the data split of this run.
        source: the data source of this run (gold or silver).
        limit: the smoke-test limit of this run, or None.
    Returns:
        Nothing.
    Purpose:
        Before a resumed run rewrites a non-empty cache, checks that it belongs to this run: the manifest, if
        present, must show the same split, source and limit, and the index, if present, must list exactly this run's texts.
    Errors:
        Raises FileExistsError if the cache was written by a run with another split, source or limit, or holds
        different texts.
    Variables:
        manifest: the path of the cache manifest.
        m: the saved manifest.
        index: the path of the cache index file.
        pd: the pandas module, imported here.
    """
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
