# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Edge encoder-cache byte budget: admission keeps the live set inside it.

The worker never evicts entries a live request still references, so a
request whose media does not fit next to the live set has to be refused
before it reaches the encoder.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import LwdBatchType
from vllm.v1.lwd_control.control_edge_scheduler import lwd_edge_engine
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
    LwdEdgeEngineCore,
)
from vllm.v1.lwd_control.control_scheduler.lwd_base_scheduler import (
    LwdBaseScheduler,
)
from vllm.v1.request import Request
from vllm.v1.worker.lwd_edge.lwd_edge_mm_cache import vision_token_bytes

_TOKEN_BYTES = 8


def _request(req_id: str, tokens: int, modality: str = "video") -> Request:
    return Request(
        req_id,
        prompt_token_ids=[1] * 16,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality=modality,
                identifier=f"{req_id}-hash",
                mm_position=PlaceholderRange(offset=0, length=tokens),
            )
        ],
    )


def _engine(*requests: Request) -> LwdEdgeEngineCore:
    engine = object.__new__(LwdEdgeEngineCore)
    engine._lwd_mm_token_bytes = _TOKEN_BYTES
    engine.scheduler = SimpleNamespace(
        requests={request.request_id: request for request in requests},
        _lwd_req_phase=LwdBaseScheduler._lwd_req_phase,
    )
    return engine


def test_request_inside_the_budget_is_admitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    engine = _engine()

    assert engine._lwd_mm_budget_reason(_request("r", 10)) is None


def test_request_over_the_budget_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    engine = _engine()

    reason = engine._lwd_mm_budget_reason(_request("r", 11))

    assert reason is not None
    assert "budget exceeded" in reason


def test_live_prefill_requests_count_towards_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    engine = _engine(_request("live", 6))

    assert engine._lwd_mm_budget_reason(_request("r", 4)) is None
    assert engine._lwd_mm_budget_reason(_request("r", 5)) is not None


def test_requests_past_prefill_no_longer_hold_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    sent = _request("sent", 10)
    sent.num_computed_tokens = sent.num_prompt_tokens
    engine = _engine(sent)

    assert engine._lwd_mm_budget_reason(_request("r", 10)) is None


def test_prompt_embeds_take_no_encoder_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    engine = _engine()

    request = _request("r", 11, modality="prompt_embeds")

    assert engine._lwd_mm_budget_reason(request) is None


def test_unknown_vision_width_disables_the_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 8)
    engine = _engine()
    engine._lwd_mm_token_bytes = None

    assert engine._lwd_mm_budget_reason(_request("r", 1000)) is None


def test_vision_token_bytes_counts_the_deepstack_levels() -> None:
    qwen_like = SimpleNamespace(
        vision_config=SimpleNamespace(
            out_hidden_size=4096, deepstack_visual_indexes=[8, 16, 24]
        )
    )
    glm_like = SimpleNamespace(vision_config=SimpleNamespace(out_hidden_size=4096))

    assert vision_token_bytes(qwen_like, torch.bfloat16) == 4096 * 4 * 2
    assert vision_token_bytes(glm_like, torch.bfloat16) == 4096 * 2
    assert vision_token_bytes(SimpleNamespace(), torch.bfloat16) is None


def test_prefix_waiter_counts_towards_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request waiting for prefix READY is not in scheduler.requests yet,
    but its bytes are committed: it enqueues without a second check."""
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    engine = _engine()
    engine._lwd_prefix_control = SimpleNamespace(
        pending={"waiter": (_request("waiter", 6), None)}
    )

    assert engine._lwd_mm_budget_reason(_request("r", 4)) is None
    assert engine._lwd_mm_budget_reason(_request("r", 5)) is not None


def test_enqueued_waiter_is_not_counted_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A speculative waiter is enqueued already; counting it again would
    reject requests that fit."""
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    enqueued = _request("spec", 6)
    engine = _engine(enqueued)
    engine._lwd_prefix_control = SimpleNamespace(pending={"spec": (enqueued, None)})

    assert engine._lwd_mm_budget_reason(_request("r", 4)) is None


def test_the_checked_request_is_not_counted_from_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The post-probe recheck runs while the request itself is still a waiter."""
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    engine = _engine()
    request = _request("r", 10)
    engine._lwd_prefix_control = SimpleNamespace(pending={"r": (request, None)})

    assert engine._lwd_mm_budget_reason(request) is None


def _queued_batch(
    req_ids: list[str],
    aborted: list[str] | None = None,
    batch_type: LwdBatchType = LwdBatchType.LWD_EMBED,
) -> SimpleNamespace:
    """One `batch_queue` entry's scheduler_output, as the engine sees it."""
    return SimpleNamespace(
        lwd_batch=SimpleNamespace(
            batch_type=batch_type,
            batch_meta=SimpleNamespace(req_ids=req_ids, aborted_req_ids=aborted or []),
        )
    )


def test_queued_request_counts_towards_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request whose last chunk is still queued is past PREFILL for the
    scheduler, but the worker has not released its entries yet."""
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    queued = _request("queued", 6)
    queued.num_computed_tokens = queued.num_prompt_tokens
    engine = _engine(queued)
    engine.batch_queue = [(None, _queued_batch(["queued"]), None)]

    assert engine._lwd_mm_budget_reason(_request("r", 4)) is None
    assert engine._lwd_mm_budget_reason(_request("r", 5)) is not None


def test_unembed_batch_is_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An UNEMBED batch recovers tokens; it encodes nothing."""
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    queued = _request("queued", 6)
    queued.num_computed_tokens = queued.num_prompt_tokens
    engine = _engine(queued)
    engine.batch_queue = [
        (None, _queued_batch(["queued"], batch_type=LwdBatchType.LWD_UNEMBED), None)
    ]

    assert engine._lwd_mm_budget_reason(_request("r", 5)) is None


def test_aborted_and_committed_queue_entries_are_counted_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    live = _request("live", 6)
    aborted = _request("aborted", 6)
    aborted.num_computed_tokens = aborted.num_prompt_tokens
    engine = _engine(live, aborted)
    engine.batch_queue = [
        (None, _queued_batch(["live", "aborted"], aborted=["aborted"]), None)
    ]

    # live counts once (it is PREFILL already), aborted not at all.
    assert engine._lwd_mm_budget_reason(_request("r", 4)) is None


def test_absent_or_none_batch_queue_is_tolerated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Assembly always installs a deque; the check must not depend on it
    (EngineCore leaves the attribute None until assembly replaces it)."""
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 80)
    engine = _engine()

    assert engine._lwd_mm_budget_reason(_request("r", 10)) is None

    engine.batch_queue = None

    assert engine._lwd_mm_budget_reason(_request("r", 10)) is None


def test_text_only_request_is_never_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request that adds no encoder-cache bytes must not be refused for
    someone else's media, even when the committed set is over budget."""
    monkeypatch.setattr(lwd_edge_engine, "LWD_MM_HASH_CACHE_MAX_BYTES", 8)
    engine = _engine(_request("live", 10))
    text_only = Request(
        "text",
        prompt_token_ids=[1] * 8,
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
    )

    assert engine._lwd_mm_budget_reason(text_only) is None
    # Media in the same state is still refused.
    assert engine._lwd_mm_budget_reason(_request("r", 1)) is not None


def test_budget_rejection_skips_the_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = object.__new__(LwdEdgeEngineCore)
    engine.scheduler = Mock()
    engine.scheduler.lwd_edge_request_active.return_value = False
    monkeypatch.setattr(engine, "_lwd_gate_reason", lambda request: None)
    monkeypatch.setattr(engine, "_lwd_mm_budget_reason", lambda request: "over")
    rejections: list[tuple[tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setattr(
        engine,
        "_lwd_send_rejection",
        lambda *args, **kwargs: rejections.append((args, kwargs)),
    )
    request = Mock(request_id="r", client_index=3, num_prompt_tokens=16)

    engine.add_request(request)

    assert rejections == [(("r", 3, "over"), {"code": "mm_budget_exceeded"})]


def test_budget_is_rechecked_after_the_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live set can grow while the probe is in flight."""
    engine = object.__new__(LwdEdgeEngineCore)
    monkeypatch.setattr(engine, "_lwd_gate_reason", lambda request: None)
    monkeypatch.setattr(engine, "_lwd_mm_budget_reason", lambda request: "over")
    rejections: list[tuple[tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setattr(
        engine,
        "_lwd_reject_after_enqueue",
        lambda *args, **kwargs: rejections.append((args, kwargs)),
    )
    request = Mock(request_id="r")

    engine._lwd_admit_and_notify(request)

    assert rejections == [((request, "over"), {"code": "mm_budget_exceeded"})]
