"""Merge a pinned small overlay with an installed robot checkout in a NEW tree."""

import shutil
from pathlib import Path

from checkpoint import digest, read


def prepare(base, output):
    base, output = Path(base).resolve(), Path(output).resolve()
    here = Path(__file__).resolve().parent
    overlay = here / "runtime_overlay"
    expected = read(here / "runtime_hashes.json")
    if output.exists():
        if read(output / "closed_loop_overlay.json") != dict(base=str(base), sha256=expected):
            raise ValueError("Existing private runtime has another base/overlay")
        for name, sha in expected.items():
            if digest(output / name) != sha:
                raise ValueError("Private runtime overlay changed: " + name)
        return output
    if not (base / "humanoidverse").is_dir():
        raise ValueError("Full installed vla-humanoid runtime/asset checkout required")
    if base == output or output.is_relative_to(base) or base.is_relative_to(output):
        raise ValueError("Private runtime must be outside the base checkout")

    def merge(source, patch, dest):
        dest.mkdir()
        names = set(p.name for p in source.iterdir()) if source.is_dir() else set()
        names |= set(p.name for p in patch.iterdir())
        for name in names - {".git", "__pycache__"}:
            old, new, target = source / name, patch / name, dest / name
            if new.is_file():
                shutil.copy2(new, target)
            elif new.is_dir():
                merge(old, new, target)
            elif old.exists():
                target.symlink_to(old, target_is_directory=old.is_dir())

    output.parent.mkdir(parents=True, exist_ok=True)
    merge(base, overlay, output)
    (output / "closed_loop_overlay.json").write_text(
        __import__("json").dumps(dict(base=str(base), sha256=expected), indent=2) + "\n"
    )
    for name, sha in expected.items():
        if digest(output / name) != sha:
            raise ValueError("Pinned runtime copy failed: " + name)
    return output
