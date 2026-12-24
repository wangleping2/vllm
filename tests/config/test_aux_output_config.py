# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.config import AuxOutputConfig, VllmConfig
from vllm.config.kv_transfer import KVRole, KVTransferConfig
from vllm.config.lwd import LwdConfig, LwdTopology
from vllm.config.model import ModelConfig
from vllm.config.utils import hash_config
from vllm.engine.arg_utils import EngineArgs

pytestmark = pytest.mark.cpu_test


def _config(
    *,
    pp: int = 1,
    dcp: int = 1,
    pcp: int = 1,
    connector: str | None = None,
    kv_role: KVRole = "kv_both",
    runner_type: str = "generate",
    is_moe: bool = True,
    sliding_window: int | None = None,
    attention_chunk_size: int | None = None,
    enable_prefix_caching: bool = True,
    adaptive_verification: bool = False,
    lwd: bool = False,
):
    return SimpleNamespace(
        lwd_config=SimpleNamespace(role="cloud") if lwd else None,
        model_config=SimpleNamespace(
            runner_type=runner_type,
            is_moe=is_moe,
            get_sliding_window=lambda: sliding_window,
            attention_chunk_size=attention_chunk_size,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
        ),
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=True),
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
        ),
        speculative_config=(
            SimpleNamespace(enable_adaptive_verification=True)
            if adaptive_verification
            else None
        ),
        kv_transfer_config=(
            None
            if connector is None
            else KVTransferConfig(
                kv_connector=connector,
                kv_role=kv_role,
            )
        ),
    )


def test_aux_output_config_defaults():
    config = AuxOutputConfig()

    assert not config.enabled
    assert not config.enable_return_routed_experts
    assert config.max_bytes is None


def test_aux_output_capture_changes_compilation_hash():
    disabled = AuxOutputConfig()
    enabled = AuxOutputConfig(enable_return_routed_experts=True)

    assert hash_config(disabled) != hash_config(enabled)


def test_legacy_routed_experts_flag_updates_aux_output_config():
    args = EngineArgs(enable_return_routed_experts=True)

    assert args.aux_output_config.enabled
    assert args.aux_output_config.enable_return_routed_experts


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"runner_type": "pooling"}, "only supports generate runners"),
        ({"is_moe": False}, "only supports MoE models"),
        ({"enable_prefix_caching": False}, "requires prefix caching"),
        (
            {"adaptive_verification": True},
            "adaptive speculative verification",
        ),
        ({"pp": 2}, "pipeline parallelism"),
        ({"dcp": 2}, "context parallelism"),
        ({"pcp": 2}, "context parallelism"),
        ({"lwd": True}, "not supported with LWD"),
    ],
)
def test_aux_output_connector_rejects_unsupported_configuration(kwargs, error):
    with pytest.raises(ValueError, match=error):
        VllmConfig._verify_aux_output_compatibility(_config(**kwargs))


@pytest.mark.parametrize(
    ("connector", "blocked"),
    [
        ("NixlConnector", True),
        ("NixlPullConnector", True),
        ("NixlPushConnector", True),
        ("MoRIIOConnector", True),
        ("MooncakeConnector", True),
        ("MooncakeStoreConnector", False),
        ("OffloadingConnector", False),
        ("LMCacheConnectorV1", False),
        ("LMCacheMPConnector", False),
        ("SimpleCPUOffloadConnector", False),
    ],
)
@pytest.mark.parametrize("kv_role", ["kv_both", "kv_producer", "kv_consumer"])
@pytest.mark.parametrize("multi", [False, True])
def test_aux_output_connector_policy_is_independent_of_role(
    connector, blocked, kv_role, multi
):
    config = _config(connector=connector, kv_role=kv_role)
    if multi:
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role=kv_role,
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"},
                    {"kv_connector": connector, "kv_role": kv_role},
                ]
            },
        )
    if blocked:
        with pytest.raises(ValueError, match=f"incompatible with {connector}"):
            VllmConfig._verify_aux_output_compatibility(config)
    else:
        VllmConfig._verify_aux_output_compatibility(config)


@pytest.mark.parametrize(
    "kwargs",
    [{"sliding_window": 4096}, {"attention_chunk_size": 4096}],
)
def test_aux_output_config_defers_attention_layout_to_kv_config(kwargs):
    VllmConfig._verify_aux_output_compatibility(_config(**kwargs))


def test_aux_output_guards_are_inactive_when_capture_is_disabled():
    config: Any = VllmConfig.__new__(VllmConfig)
    config.model_config = SimpleNamespace()
    config.aux_output_config = AuxOutputConfig()

    config._verify_aux_output_compatibility()


def _lwd_config(role: str) -> LwdConfig:
    topology = LwdTopology.from_dict(
        {
            "deployment": {
                "scene": "edge_share",
                "edges_num": 1,
                "clouds_num": 1,
                "data_plane_comm": "host",
            },
            "feature_ctrl": {"enable_early_recv": False},
            "edges": [{"id": 0, "dp": [{"dp_idx": 0, "addr": "10.0.0.1"}]}],
            "clouds": [
                {
                    "id": 0,
                    "dp": [
                        {
                            "dp_idx": 0,
                            "addr": "10.0.0.2",
                            "ctrl_port": 5550,
                            "data_port": 5560,
                        }
                    ],
                }
            ],
            "instance_links": [{"edge": 0, "cloud": 0}],
        }
    )
    return LwdConfig.from_topology("test.yaml", role, 0, topology)


def _moe_model_config(tmp_path) -> ModelConfig:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "architectures": ["MixtralForCausalLM"],
                "model_type": "mixtral",
                "num_local_experts": 8,
                "num_experts_per_tok": 2,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "vocab_size": 32,
                "max_position_embeddings": 64,
            }
        )
    )
    return ModelConfig(model=str(tmp_path), max_model_len=32)


@pytest.mark.parametrize("role", ["edge", "cloud"])
def test_aux_output_connector_rejects_lwd(role: str, tmp_path) -> None:
    """A full VllmConfig resolves lwd_config before the compatibility checks."""
    model_config = _moe_model_config(tmp_path)
    assert model_config.is_moe

    with pytest.raises(ValueError, match="not supported with LWD"):
        VllmConfig(
            model_config=model_config,
            lwd_config=_lwd_config(role),
            aux_output_config=AuxOutputConfig(enable_return_routed_experts=True),
        )

    config = VllmConfig(model_config=model_config, lwd_config=_lwd_config(role))
    assert not config.aux_output_config.enabled
