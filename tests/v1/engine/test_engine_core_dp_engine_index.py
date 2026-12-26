# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# A non-MoE data parallel rank runs as an engine of its own, but it still has
# to know which rank it is: its outputs carry the engine index, the DP
# coordinator handshake reports it as the data parallel rank, and a rank
# recognizes the START_DP_WAVE it raised itself by comparing against it.
# Left at the default, every rank would look like rank 0.

import queue
import signal as signal_module

from vllm.config import WatchdogConfig
from vllm.v1.engine import core as core_module
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState


class _FakeSignal:
    # Records nothing and leaves the signal disposition of the test process
    # alone.
    SIGTERM = signal_module.SIGTERM
    SIGINT = signal_module.SIGINT
    SIG_DFL = signal_module.SIG_DFL
    Signals = signal_module.Signals

    def signal(self, signum, handler):
        pass


class _StubParallelConfig:
    def __init__(self):
        self.data_parallel_size = 2
        self.data_parallel_rank_local = 0
        self.data_parallel_index = 0
        self.data_parallel_rank = 0
        self.numa_bind = False

    def reconfigure_for_independent_dp_rank(self):
        pass


class _StubModelConfig:
    is_moe = False


class _StubVllmConfig:
    def __init__(self):
        self.parallel_config = _StubParallelConfig()
        self.model_config = _StubModelConfig()
        self.lwd_config = None
        self.logging_config = None
        self.kv_transfer_config = None
        self.shutdown_timeout = 0
        self.watchdog_config = WatchdogConfig()


def _engine_index_built_for(monkeypatch, dp_rank: int) -> int:
    built = []

    class StubEngineCoreProc:
        def __init__(self, *args, engine_index, **kwargs):
            built.append(engine_index)
            self.shutdown_state = EngineShutdownState.RUNNING
            self.input_queue: queue.Queue = queue.Queue()

        def run_busy_loop(self):
            pass

        def shutdown(self):
            pass

        def _send_engine_dead(self):
            pass

        def has_work(self):
            return False

    monkeypatch.setattr(core_module, "signal", _FakeSignal())
    monkeypatch.setattr(core_module, "EngineCoreProc", StubEngineCoreProc)
    monkeypatch.setattr(core_module, "DPEngineCoreProc", StubEngineCoreProc)
    monkeypatch.setattr(core_module, "SignalCallback", lambda callback: None)
    monkeypatch.setattr(core_module, "configure_logging", lambda *a, **k: None)
    monkeypatch.setattr(
        core_module, "maybe_register_config_serialize_by_value", lambda *a, **k: None
    )
    monkeypatch.setattr(core_module, "set_process_title", lambda *a, **k: None)
    monkeypatch.setattr(core_module, "maybe_init_worker_tracer", lambda *a, **k: None)
    monkeypatch.setattr(core_module, "decorate_logs", lambda *a, **k: None)

    EngineCoreProc.run_engine_core(vllm_config=_StubVllmConfig(), dp_rank=dp_rank)
    assert len(built) == 1
    return built[0]


def test_independent_dp_engine_keeps_its_rank_as_engine_index(monkeypatch):
    assert _engine_index_built_for(monkeypatch, dp_rank=0) == 0
    assert _engine_index_built_for(monkeypatch, dp_rank=1) == 1
