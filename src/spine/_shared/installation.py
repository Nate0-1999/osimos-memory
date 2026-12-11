"""Detect wheel owners that would overwrite one another in this interpreter."""

import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


def is_uv_tool() -> bool:
    return (Path(sys.prefix) / "uv-receipt.toml").is_file()


def installation_conflict() -> str | None:
    for component in ("memory", "harness"):
        old, new = f"nocturne-{component}", f"osimos-{component}"
        try:
            distribution(old)
            distribution(new)
        except PackageNotFoundError:
            continue
        installer = "uv tool" if is_uv_tool() else "pipx"
        return (
            f"{old} and {new} share Python files in this environment. "
            "Recreate the environment with one distribution pair. Removing just one "
            f"can break the other. For separate commands use {installer} install "
            "'osimos-harness[memory]'."
        )
    return None
