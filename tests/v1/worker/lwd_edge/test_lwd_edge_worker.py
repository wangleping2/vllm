# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from vllm.config import DeviceConfig, VllmConfig
from vllm.config.lwd import LwdConfig, LwdTopology

pytestmark = pytest.mark.skip_global_cleanup


def _edge_config() -> LwdConfig:
    topology = LwdTopology.from_dict(
        {
            "deployment": {
                "scene": "edge_share",
                "edges_num": 1,
                "clouds_num": 1,
                "data_plane_comm": "host",
            },
            "feature_ctrl": {
                "enable_early_recv": False,
                "scramble": {
                    "enable": False,
                    "custom_factor": None,
                },
            },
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
    return LwdConfig.from_topology("test.yaml", "edge", 0, topology)


def test_cuda_auto_worker_selects_lwd_edge_only_for_edge_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "vllm._C_stable_libtorch",
        ModuleType("vllm._C_stable_libtorch"),
    )
    from vllm.platforms.cuda import CudaPlatformBase

    edge_config = VllmConfig(
        lwd_config=_edge_config(),
        device_config=DeviceConfig(device="cpu"),
    )
    native_config = VllmConfig(device_config=DeviceConfig(device="cpu"))

    CudaPlatformBase.check_and_update_config(edge_config)
    CudaPlatformBase.check_and_update_config(native_config)

    assert edge_config.parallel_config.worker_cls == (
        "vllm.v1.worker.lwd_edge.lwd_edge_worker.LwdEdgeWorker"
    )
    assert native_config.parallel_config.worker_cls == (
        "vllm.v1.worker.gpu_worker.Worker"
    )
