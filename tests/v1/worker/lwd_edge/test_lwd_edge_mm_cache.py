# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Edge multimodal encoder cache: video budgeting and byte eviction.

A video spans thousands of vision tokens, so the edge encodes video items one
at a time instead of packing a multi-video batch into one forward, and evicts
by bytes instead of entry count.
"""

from __future__ import annotations

import pytest
import torch

from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.core.sched.output import LwdEmbedBatch
from vllm.v1.worker.lwd_edge import lwd_edge_mm_cache
from vllm.v1.worker.lwd_edge.lwd_edge_mm_cache import LwdEdgeMmCache

DEVICE = torch.device("cpu")


class _RecordingEncoder(torch.nn.Module):
    """Encoder stand-in that records how many items each forward received."""

    def __init__(self, tokens_per_item: int) -> None:
        super().__init__()
        self.tokens_per_item = tokens_per_item
        self.calls: list[int] = []

    def embed_multimodal(self, **kwargs: object) -> list[torch.Tensor]:
        batch = next(iter(kwargs.values()))
        assert isinstance(batch, torch.Tensor)
        num_items = batch.shape[0]
        self.calls.append(num_items)
        return [
            torch.zeros(self.tokens_per_item, dtype=torch.float32)
            for _ in range(num_items)
        ]


class _RecordingLogger:
    """lwd_logger stand-in capturing the lines a test needs to assert on."""

    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.errors: list[str] = []

    def debug(self, fmt: str, *args: object) -> None:
        pass

    def warning(self, fmt: str, *args: object) -> None:
        self.warnings.append(fmt % args if args else fmt)

    def error(self, fmt: str, *args: object) -> None:
        self.errors.append(fmt % args if args else fmt)


def _feature(
    modality: str, identifier: str, offset: int, length: int
) -> MultiModalFeatureSpec:
    field_name = "pixel_values_videos" if modality == "video" else "pixel_values"
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {
                field_name: MultiModalFieldElem(
                    data=torch.zeros(1, 4),
                    field=MultiModalFieldConfig.batched(modality).field,
                )
            }
        ),
        modality=modality,
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def _batch() -> LwdEmbedBatch:
    return LwdEmbedBatch(
        req_ids=["r"],
        token_ids=[list(range(16))],
        prompt_offsets=[0],
    )


def test_video_items_are_encoded_one_at_a_time() -> None:
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register(
        "r",
        [
            _feature("image", "img-0", 0, 4),
            _feature("image", "img-1", 4, 4),
            _feature("video", "vid-0", 8, 4),
            _feature("video", "vid-1", 12, 4),
        ],
    )
    encoder = _RecordingEncoder(tokens_per_item=4)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert encoder.calls == [2, 1, 1]
    assert sorted(cache._hash_embeds) == ["img-0", "img-1", "vid-0", "vid-1"]


def test_live_entries_are_never_evicted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The batch reads its embeds right after encoding them.

    Evicting one makes encoder_outputs raise, which takes the whole engine
    down -- so entries a registered request still references stay put and the
    cache goes over budget with a warning instead.
    """
    monkeypatch.setattr(lwd_edge_mm_cache, "LWD_MM_HASH_CACHE_MAX_BYTES", 40)
    logger = _RecordingLogger()
    monkeypatch.setattr(lwd_edge_mm_cache, "lwd_logger", logger)
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("r", [_feature("image", "a", 0, 4), _feature("image", "b", 4, 4)])
    encoder = _RecordingEncoder(tokens_per_item=8)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert sorted(cache._hash_embeds) == ["a", "b"]
    assert len(cache.encoder_outputs("r", 0, 16)) == 2
    assert any("only live entries" in line for line in logger.warnings)


def test_released_entries_are_evicted_before_live_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finished request's embeds are garbage: they go first."""
    monkeypatch.setattr(lwd_edge_mm_cache, "LWD_MM_HASH_CACHE_MAX_BYTES", 40)
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("done", [_feature("image", "old", 0, 4)])
    encoder = _RecordingEncoder(tokens_per_item=8)
    done_batch = LwdEmbedBatch(
        req_ids=["done"], token_ids=[list(range(8))], prompt_offsets=[0]
    )
    cache.encode_missing(done_batch, encoder, DEVICE, pin_memory=False)
    cache.release_request("done")
    cache.register("r", [_feature("image", "new", 0, 4)])

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert sorted(cache._hash_embeds) == ["new"]


def test_shared_identifier_is_encoded_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two requests sharing one video encode it once and count its bytes once."""
    monkeypatch.setattr(lwd_edge_mm_cache, "LWD_MM_HASH_CACHE_MAX_BYTES", 40)
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("r1", [_feature("video", "vid", 0, 4)])
    cache.register("r2", [_feature("video", "vid", 0, 4)])
    encoder = _RecordingEncoder(tokens_per_item=8)
    batch = LwdEmbedBatch(
        req_ids=["r1", "r2"],
        token_ids=[list(range(8)), list(range(8))],
        prompt_offsets=[0, 0],
    )

    cache.encode_missing(batch, encoder, DEVICE, pin_memory=False)

    assert encoder.calls == [1]
    assert cache._hash_embeds_nbytes == 32


def test_item_larger_than_the_budget_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lwd_edge_mm_cache, "LWD_MM_HASH_CACHE_MAX_BYTES", 8)
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("r", [_feature("video", "vid-0", 0, 4)])
    encoder = _RecordingEncoder(tokens_per_item=64)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert sorted(cache._hash_embeds) == ["vid-0"]


def test_second_encode_is_a_cache_hit() -> None:
    """A repeated feature must not re-run the encoder."""
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("r", [_feature("video", "vid-0", 0, 4)])
    encoder = _RecordingEncoder(tokens_per_item=4)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)
    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert encoder.calls == [1]


def test_length_mismatch_guard_logs_and_returns_no_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard must stay loud: it silently embeds placeholders as text."""
    logger = _RecordingLogger()
    monkeypatch.setattr(lwd_edge_mm_cache, "lwd_logger", logger)
    cache = LwdEdgeMmCache(encoder_token_budget=8192)
    cache.register("r", [_feature("video", "vid-0", 0, 4)])
    encoder = _RecordingEncoder(tokens_per_item=4)
    batch = LwdEmbedBatch(req_ids=["r"], token_ids=[list(range(16))], prompt_offsets=[])

    mm_embeds, is_mm = cache.gather_chunk(batch, encoder, DEVICE, pin_memory=False)

    assert mm_embeds == []
    assert not is_mm.any()
    assert encoder.calls == []
    assert len(logger.errors) == 1
    assert "embedded as text" in logger.errors[0]


def test_images_are_split_by_the_encoder_token_budget() -> None:
    """One encoder forward must stay within the per-forward token budget."""
    cache = LwdEdgeMmCache(encoder_token_budget=8)
    cache.register("r", [_feature("image", f"img-{i}", i * 4, 4) for i in range(4)])
    encoder = _RecordingEncoder(tokens_per_item=4)

    cache.encode_missing(_batch(), encoder, DEVICE, pin_memory=False)

    assert encoder.calls == [2, 2]
    assert sorted(cache._hash_embeds) == ["img-0", "img-1", "img-2", "img-3"]


def test_oversized_item_is_encoded_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An item above the budget cannot be split, so it gets its own forward."""
    logger = _RecordingLogger()
    monkeypatch.setattr(lwd_edge_mm_cache, "lwd_logger", logger)
    cache = LwdEdgeMmCache(encoder_token_budget=4)
    cache.register(
        "r",
        [_feature("image", "big", 0, 16), _feature("image", "small", 16, 4)],
    )
    encoder = _RecordingEncoder(tokens_per_item=4)
    batch = LwdEmbedBatch(
        req_ids=["r"], token_ids=[list(range(24))], prompt_offsets=[0]
    )

    cache.encode_missing(batch, encoder, DEVICE, pin_memory=False)

    assert encoder.calls == [1, 1]
    assert any("above the per-forward budget" in line for line in logger.warnings)
