"""GGUF ingest: metadata parsing + file identity. Task A — see V0-BUILD.md."""


class ModelError(Exception):
    """Raised on unknown architecture, unknown ggml type, or malformed file."""


def file_identity(path: str) -> dict:
    """Return {"shards": [...], "shard_sha256": [...], "combined_sha256": ...}.

    Multi-shard models (-0000N-of-0000M naming): hash every shard in order.
    """
    raise NotImplementedError


def load_model(path: str) -> dict:
    """Parse GGUF metadata + tensor inventory into the model.json schema.

    See V0-BUILD.md "Interface 1". Raises ModelError on unknown
    architecture / ggml type / unclassifiable tensor — never guess.
    """
    raise NotImplementedError

# TODO(Task A): implement. Ground truth: /home/rssndr/projects/llama.cpp source.
