"""Analysis: Pareto front, report.md, recommended command. Task D — see V0-BUILD.md."""


class ReportError(Exception):
    """Raised on malformed results files."""


def load_results(path: str) -> dict:
    """Parse results.jsonl into {"run": header, "candidates": {id: rec}, "measures": [...]}."""
    raise NotImplementedError


def pareto_front(candidates: dict, measures: list[dict], objective: str) -> list[int]:
    """Non-dominated candidate ids per the objective definitions in V0-BUILD.md."""
    raise NotImplementedError


def fmt_command(candidate: dict, *, model_path: str, engine_bin: str,
                port: int, ctx: int, cache_ram_mb: int = 0) -> str:
    """Pasteable llama-server command line for a candidate."""
    raise NotImplementedError


def write_report(results_path: str, out_md: str, objective: str) -> list[int]:
    """Write report.md; return the Pareto front candidate ids."""
    raise NotImplementedError

# TODO(Task D): implement. Report must include run metadata header, Pareto table,
# dominated/excluded candidates with reasons, KV q4_0 caveats, recommended command.
