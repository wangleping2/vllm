#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare greedy outputs and top-k logprobs of two edge-cloud deployments.

Written for the PCP on/off check of the LWD cloud: collect a run against the
edge API with the cloud started one way, restart the cloud the other way,
collect again against the same prompts, and compare the two files. The prompts
are deterministic and every request is sent alone at temperature 0, so two
runs of the same configuration differ by numeric noise only. Collect that
comparison first (collect twice without changing anything): it is the noise
floor the PCP comparison has to be read against.

The prompt lengths bracket the DualChunkSwap boundaries of a PCP size N,
where every prefill is cut into 2N chunks: 2N*k - 1, 2N*k and 2N*k + 1 tokens.
The tokenizer decides the real length; the API reports it and the comparison
lists it next to every prompt.

Usage:
    python scripts/lwd/lwd_pcp_parity.py collect --url http://<edge>:8000 \\
        --model <served name> --pcp-size 2 --out pcp2.json
    python scripts/lwd/lwd_pcp_parity.py compare pcp1.json pcp2.json \\
        --report parity.md

Exit codes of ``compare``: 0 the runs agree, 1 they disagree, 2 they do not
pair up.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import urllib.request
from pathlib import Path
from typing import Any

BASE_SENTENCE = "The quick brown fox jumps over the lazy dog. "
LONG_TARGETS = (511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049)
CHARS_PER_TOKEN = 4


def prompt_targets(pcp_size: int, max_prompt_tokens: int) -> list[int]:
    """Token counts around the chunk boundaries of ``pcp_size`` PCP ranks."""
    chunks = 2 * pcp_size
    targets = {1}
    for boundary in range(chunks, max(LONG_TARGETS) + 1, chunks):
        if boundary > max_prompt_tokens:
            break
        targets.update((boundary - 1, boundary, boundary + 1))
    return sorted(length for length in targets if length <= max_prompt_tokens)


def build_prompt(target_tokens: int) -> str:
    """A deterministic prompt of roughly ``target_tokens`` tokens."""
    repetitions = target_tokens * CHARS_PER_TOKEN // len(BASE_SENTENCE) + 1
    return (BASE_SENTENCE * repetitions)[: target_tokens * CHARS_PER_TOKEN]


def request_completion(
    url: str, model: str, prompt: str, max_tokens: int, top_k: int, timeout: float
) -> dict[str, Any]:
    """One greedy completion with the top-k logprobs of every sampled token."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "logprobs": top_k,
        "seed": 0,
    }
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def collect_run(args: argparse.Namespace) -> dict[str, Any]:
    """Collect the prompt set from one deployment."""
    if args.prompts:
        lines = Path(args.prompts).read_text(encoding="utf-8").splitlines()
        prompts = [line for line in lines if line]
    else:
        targets = prompt_targets(args.pcp_size, args.max_prompt_tokens)
        prompts = [build_prompt(target) for target in targets]
    records = []
    for index, prompt in enumerate(prompts):
        response = request_completion(
            args.url, args.model, prompt, args.max_tokens, args.top_k, args.timeout
        )
        choice = response["choices"][0]
        logprobs = choice["logprobs"]
        records.append(
            {
                "id": index,
                "prompt_tokens": response["usage"]["prompt_tokens"],
                "tokens": logprobs["tokens"],
                "top_logprobs": [
                    sorted(
                        ((token, value) for token, value in top.items()),
                        key=lambda item: -item[1],
                    )
                    for top in logprobs["top_logprobs"]
                ],
                "text": choice["text"],
            }
        )
    run = {
        "url": args.url,
        "model": args.model,
        "pcp_size": args.pcp_size,
        "max_tokens": args.max_tokens,
        "top_k": args.top_k,
        "prompts": records,
    }
    Path(args.out).write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    return run


def compare_prompt(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Agreement of one prompt pair, measured up to the first differing token.

    Past a differing token the two continuations are conditioned on different
    contexts, so their logprobs are not comparable any more.
    """
    tokens_a, tokens_b = first["tokens"], second["tokens"]
    compared = min(len(tokens_a), len(tokens_b))
    divergence = next(
        (
            position
            for position in range(compared)
            if tokens_a[position] != tokens_b[position]
        ),
        None,
    )
    positions = compared if divergence is None else divergence + 1
    overlaps, deltas = [], []
    for position in range(positions):
        top_a, top_b = (
            dict(first["top_logprobs"][position]),
            dict(second["top_logprobs"][position]),
        )
        overlaps.append(
            len(top_a.keys() & top_b.keys()) / max(len(top_a.keys() | top_b.keys()), 1)
        )
        shared = top_a.keys() & top_b.keys()
        deltas.extend(abs(top_a[token] - top_b[token]) for token in shared)
    return {
        "id": first["id"],
        "prompt_tokens": first["prompt_tokens"],
        "compared": compared,
        "divergence": divergence,
        "topk_overlap": statistics.fmean(overlaps) if overlaps else 1.0,
        "logprob_delta": statistics.fmean(deltas) if deltas else 0.0,
    }


def compare_runs(first: dict[str, Any], second: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare every prompt pair of two runs; fail if the runs do not pair up."""
    if first["max_tokens"] != second["max_tokens"] or first["top_k"] != second["top_k"]:
        raise ValueError("the runs were collected with different max_tokens or top_k")
    by_id = {record["id"]: record for record in second["prompts"]}
    if [record["id"] for record in first["prompts"]] != sorted(by_id):
        raise ValueError("the runs were collected with different prompt sets")
    return [
        compare_prompt(record, by_id[record["id"]])
        for record in sorted(first["prompts"], key=lambda record: record["id"])
    ]


def summarize(results: list[dict[str, Any]]) -> dict[str, float]:
    identical = [result for result in results if result["divergence"] is None]
    return {
        "identical_rate": len(identical) / len(results),
        "topk_overlap": statistics.fmean(result["topk_overlap"] for result in results),
        "logprob_delta": statistics.fmean(
            result["logprob_delta"] for result in results
        ),
    }


def render_report(results: list[dict[str, Any]], summary: dict[str, float]) -> str:
    columns = (
        "id",
        "prompt tokens",
        "compared",
        "first divergence",
        "overlap",
        "delta",
    )
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for result in results:
        divergence = (
            result["divergence"] if result["divergence"] is not None else "none"
        )
        lines.append(
            f"| {result['id']} | {result['prompt_tokens']} | {result['compared']} | "
            f"{divergence} | {result['topk_overlap']:.3f} | "
            f"{result['logprob_delta']:.4f} |"
        )
    lines.append(
        f"\nIdentical greedy output: {summary['identical_rate']:.1%}; mean top-k "
        f"overlap {summary['topk_overlap']:.3f}; mean logprob delta "
        f"{summary['logprob_delta']:.4f}."
    )
    return "\n".join(lines) + "\n"


def compare_command(args: argparse.Namespace) -> int:
    first = json.loads(Path(args.first).read_text(encoding="utf-8"))
    second = json.loads(Path(args.second).read_text(encoding="utf-8"))
    try:
        results = compare_runs(first, second)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    summary = summarize(results)
    report = render_report(results, summary)
    print(report)
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
    agrees = (
        summary["identical_rate"] >= args.min_identical_rate
        and summary["topk_overlap"] >= args.min_topk_overlap
        and summary["logprob_delta"] <= args.max_logprob_delta
    )
    return 0 if agrees else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    collect = commands.add_parser("collect", help="collect one run from the edge API")
    collect.add_argument("--url", required=True, help="edge API base URL")
    collect.add_argument("--model", required=True, help="served model name")
    collect.add_argument(
        "--pcp-size",
        type=int,
        default=1,
        help="PCP size of the cloud; sets the prompt lengths",
    )
    collect.add_argument(
        "--max-prompt-tokens", type=int, default=512, help="longest generated prompt"
    )
    collect.add_argument(
        "--prompts", help="file with one prompt per line; replaces the generated set"
    )
    collect.add_argument(
        "--max-tokens", type=int, default=32, help="generated tokens per prompt"
    )
    collect.add_argument(
        "--top-k", type=int, default=20, help="logprobs kept per generated token"
    )
    collect.add_argument(
        "--timeout", type=float, default=600.0, help="seconds per request"
    )
    collect.add_argument("--out", required=True, help="JSON file of the run")
    collect.set_defaults(function=collect_run)

    compare = commands.add_parser("compare", help="compare two collected runs")
    compare.add_argument("first")
    compare.add_argument("second")
    compare.add_argument("--min-identical-rate", type=float, default=0.8)
    compare.add_argument("--min-topk-overlap", type=float, default=0.5)
    compare.add_argument("--max-logprob-delta", type=float, default=0.5)
    compare.add_argument("--report", help="also write the comparison as markdown")
    compare.set_defaults(function=compare_command)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "collect":
        run = args.function(args)
        print(f"collected {len(run['prompts'])} prompts into {args.out}")
        return 0
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
