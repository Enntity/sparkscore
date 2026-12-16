# SPDX-License-Identifier: Apache-2.0
"""NVIDIA Nemotron 3.5 Decision 8B. One native Sparkle call per packed read."""
import argparse
import ctypes as ct
import json
import math
import os
import threading
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from functools import lru_cache

from jinja2.sandbox import SandboxedEnvironment
from tokenizers import Tokenizer

from tools.sparkscore import render, server
from tools.sparkscore.backends import BackendError

MAX_ROWS = 32768
MAX_PAIRS = 1024


class Renderer:
    source = "NVIDIA Nemotron 3.5 Decision 8B"

    def __init__(self, path, layout, max_request=65536):
        self.max_request = max_request
        self.version = layout
        self.shared = layout == "throughput"
        self.document = lru_cache(maxsize=1)(self._document)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        dec = json.loads((path / "decision.json").read_text())
        self.labels = dec["labels"]["choice"]
        self.codes = [self.tokenizer.token_to_id(s) for s in self.labels]
        # Split the pinned template at the state and question boundaries.
        tmpl = SandboxedEnvironment().from_string((path / "decision_template.jinja").read_text())
        def fixed(part):
            text = tmpl.render(decision_part=part, decision_content="")
            return self.tokenizer.encode(text, add_special_tokens=False).ids
        self.head, self.tail = fixed("state"), fixed("question")
        if self.tail[-1] != 100 or dec["state_end_token_id"] != 101 or dec["readout_token_id"] != 100:
            raise ValueError("unexpected Nemotron control tokens")
        self.tokenizer.encode_special_tokens = True  # arbitrary request text cannot inject a mark

    def encode(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if 100 in ids or 101 in ids:
            raise render.Unsupported("reserved decision token in input")
        return ids

    def _document(self, text):
        # End inside the JSON string, just before the blank line and ticket.
        return self.head + self.encode(json.dumps({"state": text}, ensure_ascii=False)[:-2])

    # A packed document is a bidirectional prefix, independent of the ticket.
    # String states use the same blank line separator as ordinary reads.
    supports_knowledge = True

    def render(self, state, questions, knowledge=None, pack=False):
        document = []
        if pack and knowledge is not None and isinstance(state, str):
            document = self.document(knowledge)
            prefix = self.encode(json.dumps("\n\n" + state, ensure_ascii=False)[1:]) + [101]
        else:
            if knowledge is not None:
                state = knowledge + "\n\n" + state if isinstance(state, str) else {"knowledge": knowledge, "state": state}
            prefix = self.head + self.encode(json.dumps({"state": state}, ensure_ascii=False)[:-1]) + [101]
        rows = len(document) + len(prefix) * (1 if self.shared else len(questions))
        branches = []
        for name, q in questions.items():
            kind, criteria = q["type"], q.get("criteria")
            if kind == "noul":
                opts = {"false": "No, the condition does not hold.", "true": "Yes, the condition holds."}
                if set(criteria or {}) - opts.keys():
                    raise render.Unsupported("noul criteria must use false and true")
                opts.update(criteria or {})
            elif kind == "score":
                opts = {str(i): v for i, v in enumerate(criteria)}
            else:
                opts = criteria
            entries = [dict(code=self.labels[i], label=k, meaning=v) for i, (k, v) in enumerate(opts.items())]
            fields = dict(question=q.get("instructions"), options=entries)
            suffix = ", " + json.dumps(fields, ensure_ascii=False)[1:]
            ids = self.encode(suffix) + self.tail
            rows += len(ids)
            if rows > self.max_request:
                raise server.RequestError(400, {"type": "max_tokens_exceeded",
                                                "msg": f"request exceeds {self.max_request} rendered tokens"})
            branches.append(render.Branch(name, list(opts), ids, self.codes[:len(entries)]))
        if not self.shared:
            branches = [render.Branch(b.name, b.keys, prefix + b.ids, b.option_ids) for b in branches]
            prefix = []
        return render.Rendered(prefix, branches, pack=document)


def batches(prefix, branches, options, held=0):
    """Keep every question isolated. Split oversized reads only between questions."""
    start, rows, pairs = 0, held + len(prefix), 0
    for i, (suffix, codes) in enumerate(zip(branches, options, strict=True)):
        if held + len(prefix) + len(suffix) > MAX_ROWS or len(codes) > MAX_PAIRS:
            raise BackendError("single question exceeds native capacity", 400)
        if rows + len(suffix) > MAX_ROWS or pairs + len(codes) > MAX_PAIRS:
            yield branches[start:i], options[start:i]
            start, rows, pairs = i, held + len(prefix), 0
        rows += len(suffix)
        pairs += len(codes)
    if start < len(branches):
        yield branches[start:], options[start:]


class Backend:
    name = "Glitter SM121 mixed NVFP4/FP8"

    def __init__(self, path, packs=False):
        self.packs = packs
        if json.loads((path / "sparkle.json").read_text()).get("precision") == "w4a4":
            self.name = "Glitter SM121 W4A4"
        self.pending = deque()
        self.ready = threading.Condition()
        plugins = Path(os.getenv("GLITTER_SPARKLE_PATH", "/usr/local/lib/glitter/sparkles"))
        self.lib = ct.CDLL(str(plugins / "libglitter_sparkle_sparkscore.so"))
        self.lib.nemotron_load.argtypes = [ct.c_char_p]
        self.lib.nemotron_load.restype = ct.c_char_p
        self.lib.nemotron_score.argtypes = [ct.POINTER(ct.c_uint32), ct.c_int, ct.c_int,
                                            ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32),
                                            ct.c_int, ct.POINTER(ct.c_float),
                                            ct.POINTER(ct.c_uint32), ct.c_int, ct.POINTER(ct.c_int)]
        self.lib.nemotron_score.restype = ct.c_char_p
        error = self.lib.nemotron_load(os.fsencode(path / 'nemotron.glit'))
        if error:
            raise RuntimeError(error.decode())
        threading.Thread(target=self._drain, name="nemotron-gpu", daemon=True).start()

    def score(self, prefix, branches, options, pack=(), report=None):
        # The first caller runs immediately. While ctypes releases the GIL, arrivals
        # queue for the next pass. Shared-state reads must share the exact prefix.
        result = Future()
        with self.ready:
            self.pending.append((prefix, branches, options, result, pack, report))
            self.ready.notify()
        return result.result()

    def _drain(self):
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.pending)
                prefix, branches, options, future, pack, report = self.pending.popleft()
                targets = [(future, len(branches), report)]
                rows = len(pack) + len(prefix) + sum(map(len, branches))
                pairs = sum(map(len, options))
                while self.pending:
                    p, bs, opts, dest, doc, details = self.pending[0]
                    rows += sum(map(len, bs))
                    pairs += sum(map(len, opts))
                    if (rows > MAX_ROWS or pairs > MAX_PAIRS or len(branches) + len(bs) > 256
                            or p != prefix or doc != pack):
                        break
                    self.pending.popleft()
                    branches = branches + bs
                    options = options + opts
                    targets.append((dest, len(bs), details))
            try:
                probs, passes, status = self._execute(prefix, branches, options, pack)
            except Exception as error:
                for dest, _, _ in targets:
                    dest.set_exception(error)
            else:
                start = 0
                for dest, size, details in targets:
                    if details is not None and pack:
                        details["pack"] = status
                    dest.set_result((probs[start:start+size], passes))
                    start += size

    def _execute(self, prefix, branches, options, pack):
        status = "held"
        replies, passes = [], 0
        for group, choices in batches(prefix, branches, options, len(pack)):
            ids = list(prefix)
            for branch in group:
                ids.extend(branch)
            lengths = [len(b) for b in group]
            counts = [len(c) for c in choices]
            def uints(xs):
                return (ct.c_uint32 * len(xs))(*xs)
            logits = (ct.c_float * sum(counts))()
            hit = ct.c_int()
            error = self.lib.nemotron_score(uints(ids), len(ids), len(prefix), uints(lengths),
                                            uints(counts), len(group), logits, uints(pack), len(pack), ct.byref(hit))
            if pack and not hit.value:
                status = "built"
            if error:
                raise BackendError(error.decode())
            passes += 1
            pos = 0
            for size in counts:
                values = logits[pos:pos + size]
                if not all(map(math.isfinite, values)):
                    raise BackendError("non-finite Nemotron logits")
                peak = max(values)
                exp = [math.exp(v - peak) for v in values]
                total = math.fsum(exp)
                replies.append([v / total for v in exp])
                pos += size
        return replies, passes, status


class Service(server.Service):
    def warm(self, text):
        return super().warm(text) if getattr(self.backend, "packs", False) else ("off", 0)

    def limits(self):
        return dict(super().limits(), max_images=0, max_image_bytes=0)

    def models(self):
        description = f"{self.renderer.source}, {self.renderer.version}, {self.backend.name}"
        return {"models": [dict(name=n, description=description, release_date=self.config.release_date)
                           for n in self.config.names]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8015)
    parser.add_argument("--layout", choices=["accuracy", "throughput"], default="accuracy")
    parser.add_argument("--packs", type=int, choices=[0, 1], default=1)
    parser.add_argument("--knowledge-dir", type=Path)
    args = parser.parse_args()
    cfg = server.Config(model_id="sparkscore-nemotron", release_date="2026-12-15",
                        api_key=os.getenv("SPARKSCORE_API_KEY"))
    service = Service(Renderer(args.model, args.layout, cfg.per_request_context), Backend(args.model, bool(args.packs)), cfg)
    if args.knowledge_dir:
        service.library.load(directory=str(args.knowledge_dir))
    server.serve(service, args.host, args.port, quiet=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
