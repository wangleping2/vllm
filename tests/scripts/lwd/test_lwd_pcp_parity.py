# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for scripts/lwd/lwd_pcp_parity.py, the PCP on/off check of the LWD cloud.

The suite is stdlib + pytest only: the script has no vllm dependency.
"""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "lwd" / "lwd_pcp_parity.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("lwd_pcp_parity", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(ids: list[int], tokens: list[str], other_top: str) -> dict[str, Any]:
    """One prompt record: every position offers ``tokens[pos]`` and ``other_top``."""
    return {
        "id": ids[0],
        "prompt_tokens": 7,
        "tokens": tokens,
        "top_logprobs": [[[token, -0.1], [other_top, -2.0]] for token in tokens],
    }


def test_prompt_lengths_bracket_the_chunk_boundaries() -> None:
    """PCP=2 cuts every prefill into four chunks; the lengths step through
    one below, at and above each multiple of four."""
    script = _load_script()

    targets = script.prompt_targets(pcp_size=2, max_prompt_tokens=64)

    assert targets[:7] == [1, 3, 4, 5, 7, 8, 9]
    assert targets[-2:] == [63, 64]
    assert 65 not in targets


def test_compare_measures_up_to_the_first_divergence() -> None:
    """Past a differing token the continuations are conditioned on different
    contexts, so only the positions up to it are measured."""
    script = _load_script()
    first = _record([0], ["a", "b", "c"], other_top="x")
    second = _record([0], ["a", "x", "c"], other_top="b")

    result = script.compare_prompt(first, second)

    assert result["divergence"] == 1
    assert result["compared"] == 3
    # Position 0 shares one of three candidates, position 1 (the divergence)
    # shares both; the third position is not measured.
    assert result["topk_overlap"] == pytest.approx((1 / 3 + 1) / 2)
    # Shared candidates: `a` with the same logprob, `b` and `x` with 1.9 apart.
    assert result["logprob_delta"] == pytest.approx(1.9 * 2 / 3)


def test_compare_runs_rejects_runs_that_do_not_pair_up() -> None:
    script = _load_script()
    run = {
        "max_tokens": 2,
        "top_k": 2,
        "prompts": [_record([0], ["a", "b"], other_top="x")],
    }
    other = {
        "max_tokens": 2,
        "top_k": 2,
        "prompts": [_record([1], ["a", "b"], other_top="x")],
    }

    with pytest.raises(ValueError, match="different prompt sets"):
        script.compare_runs(run, other)

    with pytest.raises(ValueError, match="different max_tokens"):
        script.compare_runs(run, {**other, "max_tokens": 3})


def test_collect_sends_greedy_requests_and_keeps_the_top_k(monkeypatch) -> None:
    script = _load_script()
    requests: list[dict] = []

    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        body = {
            "choices": [
                {
                    "text": "a b",
                    "logprobs": {
                        "tokens": ["a", "b"],
                        "top_logprobs": [{"x": -3.0, "a": -0.5}, {"b": -0.2}],
                    },
                }
            ],
            "usage": {"prompt_tokens": 7},
        }
        return io.BytesIO(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(script.urllib.request, "urlopen", urlopen)
    args = script.parse_args(
        [
            "collect",
            "--url",
            "http://edge:8000/",
            "--model",
            "m",
            "--pcp-size",
            "2",
            "--max-prompt-tokens",
            "8",
            "--out",
            "/dev/null",
        ]
    )

    run = script.collect_run(args)

    assert [request["temperature"] for request in requests] == [0] * 6
    assert all(request["logprobs"] == 20 for request in requests)
    assert [record["prompt_tokens"] for record in run["prompts"]] == [7] * 6
    # The candidates of every position are sorted by logprob.
    assert run["prompts"][0]["top_logprobs"][0] == [("a", -0.5), ("x", -3.0)]
