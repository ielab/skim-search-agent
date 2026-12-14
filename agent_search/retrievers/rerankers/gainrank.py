"""GainRank: Qwen3-Reranker-0.6B fine-tunes that score a candidate by its marginal gain over what
the agent has already read (ielabgroup/GainRank-0.6B-*; docs/GAINRANK.md).

Every search is scored pointwise: the input is the agent state (main question, the documents read
so far with the reasoning written right after each, the current reasoning, the current search)
plus one candidate. The fields a version reads (V1 to V5) and its target (gain, relevant,
covered) come from the checkpoint's own `student.json`. The prompt is built by the checkpoint's
own `student.py`, the code used in training, so the input matches training token for token.
The score is logit("yes") - logit("no") at the last position.

The agent state comes from the episode context (`agent_search.training.history.CURRENT`), which
the loop and Responses drivers set. Outside an episode the state is empty (question = search).

BrowseComp-Plus text opens with YAML front matter; training text is "title\\nbody". `clean`
drops the front matter from candidates and read documents, so a document without a title
keeps its first body line as the title line.

Select with `retrieval.rerank_method: gainrank` and `retrieval.rerank_model:` a GainRank repo id or a
local download of one (main branch, the last checkpoint). `retrieval.rerank_batch_size` sets the
candidates per forward pass (20 is the authors' default).
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from typing import Optional, Sequence

from agent_search.retrievers.rerankers.base import Candidate, Reranker, register_reranker

FRONT = re.compile(r"^---\s*\n.*?\n---\s*\n", re.S)
DEFAULT_MODEL = "ielabgroup/GainRank-0.6B-V5-gain"


def clean(text: str) -> str:
    """`title\\nbody` without BrowseComp-Plus's YAML front matter."""
    text = text or ""
    if FRONT.match(text):
        return FRONT.sub("", text, count=1)
    head, _, rest = text.partition("\n")
    return head + "\n" + FRONT.sub("", rest, count=1) if FRONT.match(rest) else text


def read_state(ctx) -> list:
    """`[(doc_id, cleaned text, reasoning after reading)]`: every document opened so far, once,
    in opening order."""
    read, seen = [], set()
    for it in getattr(ctx, "interactions", None) or []:
        for d, text, reasoning in it.get("visits") or []:
            if d not in seen:
                seen.add(d)
                read.append((d, clean(text or ""), reasoning or ""))
    return read


_MODELS: dict = {}
_MODELS_LOCK = threading.Lock()


def _shared(model: str, device: Optional[str]):
    """One loaded checkpoint per process: (student module, path, student.json, model, encoder,
    (yes_id, no_id), lock). Worker threads build their engines at the same time; loading under
    one lock keeps them from importing transformers at once (an ImportError) and from loading
    the model once per thread."""
    key = (model, device or "auto")
    with _MODELS_LOCK:
        if key not in _MODELS:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            path = model
            if not os.path.isdir(path):
                from huggingface_hub import snapshot_download
                path = snapshot_download(model)
            if path not in sys.path:
                sys.path.insert(0, path)
            import student                               # the checkpoint's own prompt builder
            meta = json.load(open(os.path.join(path, "student.json")))
            tok = AutoTokenizer.from_pretrained(path, padding_side="left")
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            # cuDNN attention fails on long GainRank inputs ("mha_graph.execute ... is_good()");
            # the other SDPA kernels compute the same scores.
            torch.backends.cuda.enable_cudnn_sdp(False)
            net = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
            enc = student.Encoder(tok, student.Prompt(meta["variant"], meta["label"], meta["memory"]))
            ids = (tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no"))
            _MODELS[key] = (student, path, meta, net, enc, ids, threading.Lock())
    return _MODELS[key]


@register_reranker
class GainRankReranker(Reranker):
    name = "gainrank"
    default_model = DEFAULT_MODEL
    default_max_length = 8192        # unused: student.py sets each version's own limit

    def __init__(self, model: str = DEFAULT_MODEL, batch_size: int = 20, max_length: int = 8192,
                 device: Optional[str] = None):
        (self._student, self.path, self.meta, self.model, self.enc, self.ids, self.lock) = _shared(model, device)
        self.batch = int(batch_size)

    def state(self, query: str):
        from agent_search.training.history import CURRENT
        ctx = CURRENT.get()
        if ctx is None:
            return {"question": query, "reasoning": "", "query": query}, []
        return {"question": ctx.question, "reasoning": ctx.current_reasoning or "", "query": query}, read_state(ctx)

    def rerank(self, query: str, candidates: Sequence[Candidate], k: Optional[int] = None) -> list[tuple[str, float]]:
        import torch
        if not candidates:
            return []
        step, read = self.state(query)
        cands = [(str(d), clean(t)) for d, t in candidates]
        self._debug(step, read, cands)
        out: list = []
        with self.lock, torch.no_grad():
            for i in range(0, len(cands), self.batch):
                out += self._score(step, read, cands[i:i + self.batch])
        ranked = sorted(zip([d for d, _ in cands], out), key=lambda x: -x[1])
        return ranked[:k] if k else ranked

    def _score(self, step, read, cands) -> list:
        """Scores one batch. A batch that runs out of GPU memory is split in half and retried, down
        to one candidate; a single candidate that still fails raises."""
        import torch
        try:
            s, _ = self._student.scores(self.model, self.enc, [(step, read, cands)], *self.ids)
            return s.tolist()
        except torch.OutOfMemoryError:
            if len(cands) == 1:
                raise
        torch.cuda.empty_cache()
        h = len(cands) // 2
        return self._score(step, read, cands[:h]) + self._score(step, read, cands[h:])

    def _debug(self, step, read, cands) -> None:
        """`GAINRANK_DEBUG_FILE`: the first `GAINRANK_DEBUG_N` (default 20) searches of the process
        write the agent state and one decoded prompt there, for the pre-run check."""
        path = os.environ.get("GAINRANK_DEBUG_FILE")
        if not path:
            return
        n = getattr(self, "_debugged", 0)
        if n >= int(os.environ.get("GAINRANK_DEBUG_N", "20")):
            return
        self._debugged = n + 1
        ids, mask = self.enc.encode(step, read, cands[:1])
        rec = {"step": step, "read": [{"id": d, "title": t.split("\n", 1)[0], "reasoning": r[:300]} for d, t, r in read],
               "prompt": self.enc.tok.decode(ids[0][mask[0].bool()]), "n_cands": len(cands)}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def prompt_text(self, query: str, candidate: Candidate) -> str:
        """The decoded prompt for one candidate, for the pre-run check."""
        step, read = self.state(query)
        ids, mask = self.enc.encode(step, read, [(str(candidate[0]), clean(candidate[1]))])
        return self.enc.tok.decode(ids[0][mask[0].bool()])

    def describe(self) -> dict:
        return {"reranker": self.name, "model": self.path, "variant": self.meta.get("variant"),
                "label": self.meta.get("label"), "memory": self.meta.get("memory"), "batch_size": self.batch}


__all__ = ["GainRankReranker", "clean", "read_state", "DEFAULT_MODEL"]
