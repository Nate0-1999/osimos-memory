"""Detect wheel owners that would overwrite one another in this interpreter."""

from importlib.metadata import PackageNotFoundError, distribution


def installation_conflict() -> str | None:
    for component in ("memory", "harness"):
        old, new = f"nocturne-{component}", f"osimos-{component}"
        try:
            distribution(old)
            distribution(new)
        except PackageNotFoundError:
            continue
        return (
            f"{old} and {new} share Python files in this environment. "
            "Recreate the environment with one distribution pair. Removing just one "
            "can break the other. For separate commands use pipx install 'osimos-harness[memory]'."
        )
    return None
