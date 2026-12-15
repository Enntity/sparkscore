# SPDX-License-Identifier: Apache-2.0
"""Replay demo/requests.cjs JSONL, keeping every response and endpoint timing."""
import argparse
import hashlib
import json
import os
import statistics
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from .run import _endpoint_info, _percentile, check_answer


def predictions(case, response):
    result = {}
    for name, question in case["questions"].items():
        answer = response["answers"][name]
        keys, probs = check_answer(question, answer)
        best = keys[probs.index(max(probs))]
        result[name] = (best == "true" if question["type"] == "noul" else
                        int(best) if question["type"] == "score" else best)
    return result


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["scene"]].append(row)
    for scene, rows in groups.items():
        t = [r["wall_ms"] for r in rows]
        hits = [r["predictions"][k] == v for r in rows for k, v in r["expected"].items()]
        print(scene, len(t), f"p50 {statistics.median(t):.2f} p95 {_percentile(t, .95):.2f} ms",
              f"labeled {sum(hits)}/{len(hits)}" if hits else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8015")
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--handbook", type=Path, default=Path("demo/acme-handbook.md"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--scenes", nargs="+")
    args = ap.parse_args()
    cases = [json.loads(line) for line in args.cases.read_text().splitlines()]
    if args.scenes:
        cases = [r for r in cases if r["scene"] in args.scenes]
    if not cases or args.repeat < 1:
        ap.error("empty replay")
    args.out.mkdir(parents=True, exist_ok=False)
    raw = args.out / "raw"
    raw.mkdir()
    url = args.endpoint.rstrip("/")
    info = _endpoint_info(url)
    if info["/v1/models"]["models"][0]["name"] != args.model:
        raise ValueError("unexpected serving model")
    info.update(cases_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(), args=vars(args))
    headers = {"Content-Type": "application/json"}
    if os.getenv("SPARKSCORE_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["SPARKSCORE_API_KEY"]

    def send(body, path="/v1/systemone", method="POST"):
        req = urllib.request.Request(url + path, json.dumps(body).encode(), headers, method=method)
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as resp:
            payload = resp.read()
            elapsed = (time.perf_counter() - start) * 1000
            return dict(response=json.loads(payload), wall_ms=elapsed, timing=resp.headers.get("Server-Timing"),
                        passes=resp.headers.get("X-SparkScore-Passes"), pack_tokens=resp.headers.get("X-SparkScore-Pack-Tokens"))

    def run(case):
        body = {k: case[k] for k in ("state", "questions", "knowledge_name") if k in case}
        row = send(dict(body, model=args.model))
        return dict(row, id=case["id"], scene=case["scene"], expected=case.get("expected", {}),
                    predictions=predictions(case, row["response"]))

    if any("knowledge_name" in c for c in cases):
        info["handbook_sha256"] = hashlib.sha256(args.handbook.read_bytes()).hexdigest()
        info["register"] = send({"text": args.handbook.read_text()}, "/v1/knowledge/acme-handbook", "PUT")
    info["warmup"] = run(cases[0])
    (raw / "manifest.json").write_text(json.dumps(info, default=str, indent=2) + "\n")
    for i in range(args.repeat):
        records = []
        with (raw / f"run-{i+1}.jsonl").open("x") as dst:
            for case in cases:
                record = run(case)
                records.append(record)
                print(json.dumps(record), file=dst, flush=True)
        summarize(records)
    (args.out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  raw/{p.name}\n" for p in sorted(raw.iterdir())))


if __name__ == "__main__":
    main()
