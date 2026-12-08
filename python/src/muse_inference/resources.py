from pathlib import Path


def resource_path(name: str) -> Path:
    source = Path(__file__).resolve()
    root = source.parents[3]
    if source == root / "python/src/muse_inference/resources.py":
        return root / name
    return source.parent / name


def native_dir() -> Path:
    return Path(__file__).with_name("_native")
