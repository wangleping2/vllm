# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import PreTrainedConfig

from vllm.config import (
    CUDAGraphMode,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.engram import model_has_engram_layers
from vllm.config.model import ModelConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.distributed.parallel_state import (
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.lwd import model_runner as lwd_model_runner_module
from vllm.v1.worker.gpu.lwd.model_runner import (
    LwdCloudModelRunnerV2,
    _validate_lwd_v2_config,
)
from vllm.v1.worker.gpu.lwd.model_state import LwdCloudModelState
from vllm.v1.worker.gpu.lwd.mtp_speculator import LwdCloudMTPSpeculator
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.worker_base import WorkerBase


class _EmbeddingModel(torch.nn.Module):
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.bfloat16)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * 2


class _CustomStateModel(_EmbeddingModel):
    def get_model_state_cls(self) -> type[DefaultModelState]:
        return DefaultModelState


def _model_config(tmp_path, model_type: str = "qwen3") -> ModelConfig:
    config_cls = type("_TestConfig", (PreTrainedConfig,), {"model_type": model_type})
    hf_config = config_cls(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=2,
        vocab_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
    )
    hf_config.save_pretrained(tmp_path)
    return ModelConfig(model=str(tmp_path), enable_prompt_embeds=True, max_model_len=16)


def _dspark_config(tmp_path) -> VllmConfig:
    speculative_config = SpeculativeConfig(
        method="draft_model",
        target_model_config=_model_config(tmp_path),
        target_parallel_config=ParallelConfig(),
        model=str(tmp_path),
        num_speculative_tokens=2,
    )
    speculative_config.method = "dspark"
    return VllmConfig(
        model_config=_model_config(tmp_path),
        speculative_config=speculative_config,
    )


@pytest.fixture
def distributed_runtime(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "29519")
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(backend="gloo")
        initialize_model_parallel()
        yield
        destroy_model_parallel()


def test_lwd_v2_allows_pcp_for_text_models(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    config.parallel_config.prefill_context_parallel_size = 2

    _validate_lwd_v2_config(config)


def test_lwd_v2_pcp_rejects_dspark(tmp_path) -> None:
    """DSpark with PCP is not analysed for LWD yet; standard MTP is."""
    config = _dspark_config(tmp_path)
    config.parallel_config.prefill_context_parallel_size = 2

    with pytest.raises(ValueError, match="DSpark with PCP is deferred"):
        _validate_lwd_v2_config(config)


def _multimodal_pcp_config(tmp_path, *, language_model_only: bool) -> VllmConfig:
    config = VllmConfig(model_config=_model_config(tmp_path))
    config.model_config.multimodal_config = MultiModalConfig(
        language_model_only=language_model_only
    )
    config.parallel_config.prefill_context_parallel_size = 2
    return config


def test_lwd_v2_pcp_rejects_multimodal_inputs(tmp_path) -> None:
    config = _multimodal_pcp_config(tmp_path, language_model_only=False)

    with pytest.raises(ValueError, match="language-model-only"):
        _validate_lwd_v2_config(config)


def test_lwd_v2_pcp_allows_a_multimodal_model_run_as_language_model(
    tmp_path,
) -> None:
    # --language-model-only sets every modality limit to 0: the model has no
    # way to receive an MM input under PCP.
    config = _multimodal_pcp_config(tmp_path, language_model_only=True)

    _validate_lwd_v2_config(config)


def test_lwd_v2_pcp_allows_engram_layers(tmp_path) -> None:
    """V4.1 under PCP: the Ascend cloud hashes its rank-local rows and takes
    the edge's prompt hashes per rank, so Engram layers are no longer a
    reason to reject the configuration. Qwen4-Exp is the text-only model
    `model_has_engram_layers` recognizes with the fewest config fields."""
    config_cls = type(
        "_TestEngramConfig", (PreTrainedConfig,), {"model_type": "qwen4_exp"}
    )
    hf_config = config_cls(
        architectures=["Qwen4ExpForCausalLM"],
        hidden_size=2,
        vocab_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        text_config={"num_hidden_layers": 1, "ple_layer_ids": [1], "eos_token_id": 2},
    )
    hf_config.save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), enable_prompt_embeds=True, max_model_len=16
        )
    )
    config.parallel_config.prefill_context_parallel_size = 2
    assert model_has_engram_layers(config.model_config)

    _validate_lwd_v2_config(config)


def test_lwd_sample_collects_down_payload_on_the_pcp0_tp0_rank_only(
    monkeypatch,
) -> None:
    """Under PCP every PCP rank restores the global hidden states. Only
    (PCP 0, TP 0), the rank the executor reports and the endpoint sends from,
    collects the DOWN payload; the other ranks still sample."""
    pcp_group = SimpleNamespace(rank_in_group=1)
    monkeypatch.setattr(lwd_model_runner_module, "get_pcp_group", lambda: pcp_group)
    monkeypatch.setattr(
        lwd_model_runner_module,
        "get_tp_group",
        lambda: SimpleNamespace(rank_in_group=0),
    )
    native_sample = mock.Mock(return_value=(None, None, None))
    monkeypatch.setattr(GPUModelRunner, "sample", native_sample)
    runner = LwdCloudModelRunnerV2.__new__(LwdCloudModelRunnerV2)
    runner.model_state = mock.Mock()
    runner.model_state.take_lwd_sample_logits.return_value = None
    runner._lwd_pending_down_payload = "collected earlier"
    batch = InputBatch.make_dummy(1, 2, InputBuffers(1, 2, torch.device("cpu")))

    # The TP0 rank of another PCP slice samples and leaves the payload alone.
    runner.sample(torch.zeros(2, 1), batch, None)
    native_sample.assert_called_once()
    runner.model_state.clear_lwd_sample_logits.assert_not_called()
    assert runner._lwd_pending_down_payload == "collected earlier"

    # (PCP 0, TP 0) collects: it clears the captured logits first.
    pcp_group.rank_in_group = 0
    runner.sample(torch.zeros(2, 1), batch, None)
    runner.model_state.clear_lwd_sample_logits.assert_called_once()
    assert runner._lwd_pending_down_payload is None


def test_lwd_v2_rejects_batch_sharded_sampling() -> None:
    config = VllmConfig()
    config.parallel_config.enable_batch_sharded_sampling = True

    with pytest.raises(ValueError, match="batch-sharded sampling"):
        _validate_lwd_v2_config(config)


def test_lwd_v2_engram_allows_eager(tmp_path) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    config.model_config.hf_text_config.engram_layer_ids = [1]
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE

    _validate_lwd_v2_config(config)


@pytest.mark.parametrize("mode", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
def test_lwd_v2_engram_allows_cudagraphs(tmp_path, mode: CUDAGraphMode) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    config.model_config.hf_text_config.engram_layer_ids = [1]
    config.compilation_config.cudagraph_mode = mode

    _validate_lwd_v2_config(config)


def test_lwd_v2_allows_eager_dspark(tmp_path) -> None:
    config = _dspark_config(tmp_path)
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE

    _validate_lwd_v2_config(config)


def test_lwd_v2_dspark_allows_cudagraphs(tmp_path) -> None:
    config = _dspark_config(tmp_path)
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL

    _validate_lwd_v2_config(config)


def test_lwd_v2_rejects_dspark_adaptive_verification(tmp_path) -> None:
    config = _dspark_config(tmp_path)
    assert config.speculative_config is not None
    config.speculative_config.enable_adaptive_verification = True

    with pytest.raises(ValueError, match="adaptive verification is deferred"):
        _validate_lwd_v2_config(config)


def test_lwd_runner_selects_default_lwd_state(tmp_path, distributed_runtime) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    runner = LwdCloudModelRunnerV2(config, torch.device("cpu"))
    runner.model = _EmbeddingModel()

    state = runner.create_model_state()

    assert type(state) is LwdCloudModelState


def test_lwd_runner_maps_custom_default_state(tmp_path, distributed_runtime) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    runner = LwdCloudModelRunnerV2(config, torch.device("cpu"))
    runner.model = _CustomStateModel()

    state = runner.create_model_state()

    assert type(state) is LwdCloudModelState


def test_lwd_runner_selects_lwd_mtp_speculator(tmp_path, distributed_runtime) -> None:
    speculative_config = SpeculativeConfig(
        method="draft_model",
        target_model_config=_model_config(tmp_path),
        target_parallel_config=ParallelConfig(),
        model=str(tmp_path),
        num_speculative_tokens=1,
    )
    speculative_config.method = "mtp"
    config = VllmConfig(
        model_config=_model_config(tmp_path),
        speculative_config=speculative_config,
    )

    runner = LwdCloudModelRunnerV2(config, torch.device("cpu"))

    assert isinstance(runner.speculator, LwdCloudMTPSpeculator)


def test_lwd_runner_binds_prompt_stage_with_torch_global_rank(
    tmp_path, distributed_runtime
) -> None:
    config = VllmConfig(model_config=_model_config(tmp_path))
    runner = LwdCloudModelRunnerV2(config, torch.device("cpu"))
    runner.model = _EmbeddingModel()
    runner.worker = WorkerBase(
        vllm_config=config,
        local_rank=0,
        rank=7,
        distributed_init_method="",
    )

    runner.load_model(model=runner.model)

    assert runner.model_state.lwd_input_assembler._local_rank == 0
