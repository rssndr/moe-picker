"""Benchmark protocol: server lifecycle, measurement, thermal sampling, ordering.

Task C — see V0-BUILD.md. Prior art: /home/rssndr/projects/bench/ctx256k-sweep.sh
and /home/rssndr/projects/bench/engine-comparison/bench.py.
"""


class BenchError(Exception):
    """Raised on server start failure, timeout, or benchmark failure."""


class Server:
    """llama-server lifecycle for one candidate at a time."""

    def __init__(self, engine_bin: str, model_path: str, port: int = 8181,
                 base_flags: list[str] | None = None):
        raise NotImplementedError

    def start(self, candidate_flags: list[str], log_path: str) -> float:
        """Start server with candidate flags; return load time in seconds.

        Raises BenchError on failure/timeout. Logs stderr to log_path.
        """
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def props(self) -> dict:
        raise NotImplementedError


class ClockSampler:
    """Polls nvidia-smi during a run: clocks, VRAM, throttle reasons."""

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> dict:
        """Return {"clock_avg_mhz", "vram_peak_mb", "throttle", "samples"}.

        Degrades to nulls (recorded) if nvidia-smi is unavailable.
        """
        raise NotImplementedError


def parse_timings(completion_response: dict) -> dict:
    """Extract llama-server `timings` into ttft/decode/prefill inputs."""
    raise NotImplementedError


def make_order(candidate_ids: list[int], strategy: str = "interleaved",
               rounds: int = 2, seed: int = 0) -> list[int]:
    """Execution order. strategies: interleaved (A-B-A-B), sequential, random."""
    raise NotImplementedError


def run_candidate(server: Server, candidate: dict, *, runs: int,
                  cooldown_s: float, clock_sampler: ClockSampler | None = None,
                  prefill_prompt: str | None = None) -> list[dict]:
    """Load + warmup (discarded) + optional prefill probe + N measured runs.

    Returns measure records; the cli calls this once per plan visit and
    fills "order" from the make_order plan.
    """
    raise NotImplementedError

# TODO(Task C): implement. Unit tests must mock subprocess/urllib — no real server needed.
