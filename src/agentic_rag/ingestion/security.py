"""Path security and file discovery (TECH_STACK: Loaders, Path trust).

A path the operator names on the command line is trusted (its resolved directory is the trusted root);
every other source must resolve under ``ingest.allowed_roots``. Symlinks never lead outside the root.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from agentic_rag.config.schema import IngestConfig
from agentic_rag.errors import RagError


def ensure_data_dir(path: Path) -> Path:
    """Create ``data_dir`` with mode 0700 (and tighten an existing one)."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path


def _not_allowed(reason: str, path: Path) -> RagError:
    return RagError(
        "PATH_NOT_ALLOWED", f"Path is not allowed ({reason}): {path.name}", {"reason": reason, "path": str(path)}
    )


def _under(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def resolve_under_roots(path: Path, roots: Iterable[Path]) -> Path:
    """``resolve(strict=True)`` then require the result to sit under one of ``roots``."""
    try:
        resolved = Path(path).resolve(strict=True)
    except FileNotFoundError:
        raise RagError("NOT_FOUND", f"Path does not exist: {Path(path).name}", {"path": str(path)}) from None
    except (OSError, RuntimeError, ValueError):  # ValueError: embedded NUL byte
        raise _not_allowed("unresolvable", Path(path)) from None
    for root in roots:
        try:
            if _under(resolved, Path(root).resolve()):
                return resolved
        except OSError:
            continue
    raise _not_allowed("outside allowed roots", Path(path))


def check_no_overlap(source_root: Path, data_dir: Path) -> None:
    """Symmetric rule: a source containing ``data_dir`` or sitting inside it is rejected."""
    source, data = Path(source_root).resolve(), Path(data_dir).resolve()
    if _under(source, data) or _under(data, source):
        raise _not_allowed("overlaps data_dir", source)


def _glob_regex(pattern: str) -> re.Pattern[str]:
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def _matches(patterns: list[str], rel: str) -> bool:
    return any(_glob_regex(p).match(rel) for p in patterns)


def discover_files(
    path: Path, cfg: IngestConfig, *, trusted_root: Path
) -> tuple[list[Path], list[RagError]]:
    """Files under ``path`` (a file or directory) that stay under ``trusted_root``.

    Returns ``(files, failures)``; a symlink that escapes the root is a ``PATH_NOT_ALLOWED`` failure.
    """
    root = Path(trusted_root).resolve()
    failures: list[RagError] = []
    files: list[Path] = []
    top = Path(path)

    def admit(entry: Path) -> Path | None:
        """Resolve a file entry; None means skip (a failure may have been recorded)."""
        if entry.is_symlink():
            try:
                target = entry.resolve(strict=True)
            except (OSError, RuntimeError):
                failures.append(_not_allowed("broken symlink", entry))
                return None
            if not _under(target, root):
                failures.append(_not_allowed("symlink escapes root", entry))
                return None
            return target if cfg.follow_symlinks else None
        resolved = entry.resolve()
        return resolved if _under(resolved, root) else None

    if top.is_file():
        target = top.resolve()
        if not _under(target, root):
            return [], [_not_allowed("symlink escapes root" if top.is_symlink() else "outside root", top)]
        return [target], []
    base = top.resolve()
    seen: set[Path] = set()

    def walk(directory: Path) -> None:
        real = directory.resolve()
        if real in seen:
            return
        seen.add(real)
        for entry in sorted(directory.iterdir(), key=lambda p: p.name):
            rel = entry.relative_to(base).as_posix()
            if _matches(cfg.exclude_globs, rel):
                continue
            if entry.is_dir():
                if entry.is_symlink():
                    target = entry.resolve()
                    if not _under(target, root):
                        failures.append(_not_allowed("symlink escapes root", entry))
                        continue
                    if not cfg.follow_symlinks:
                        continue
                if cfg.recursive:
                    walk(entry)
            elif entry.is_file() or entry.is_symlink():
                if not _matches(cfg.include_globs, rel):
                    continue
                resolved_target = admit(entry)
                if resolved_target is not None:
                    files.append(resolved_target)

    walk(base)
    return sorted(set(files)), failures


__all__ = [
    "check_no_overlap",
    "discover_files",
    "ensure_data_dir",
    "resolve_under_roots",
]
