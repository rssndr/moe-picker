"""Placement model: byte accounting + candidate frontier. Task B — see V0-BUILD.md."""


class PlacementError(Exception):
    """Raised on unsupported architecture features (shared/latent experts)."""


def kv_bytes(model: dict, ctx: int, kv_type: str) -> int:
    """KV cache bytes for the given context length and KV quant type."""
    raise NotImplementedError


def enumerate_candidates(model: dict, *, vram_cap_mb: int, ctx: int,
                         ub_grid: list[int], kv_grid: list[str],
                         nkvo: bool = False, margin_mb: int = 512) -> list[dict]:
    """Enumerate the ncmoe × ub × KV frontier per V0-BUILD.md Interface 2.

    Emits every candidate (feasible or not) with canonical flags.
    When nkvo=True, KV bytes are excluded from the VRAM budget (KV on CPU).
    Raises PlacementError on shared/latent experts (v0: fail loudly).
    """
    raise NotImplementedError

# TODO(Task B): implement. Code against the model.json schema in V0-BUILD.md.
