"""Path security and file discovery (TECH_STACK: Loaders, Path trust).

A path the operator names on the command line is trusted (its resolved directory is the trusted root);
every other source must resolve under ``ingest.allowed_roots``. Symlinks never lead outside the root.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import structlog

from agentic_rag.config.schema import IngestConfig
from agentic_rag.errors import RagError

log = structlog.get_logger("agentic_rag.ingestion.security")


def ensure_data_dir(path: Path) -> Path:
    """Create ``data_dir`` with mode 0700. An existing directory is left as it is (it may be shared): a mode that
    others can read or write only produces a warning. Any OS failure is a typed ``CONFIG_INVALID``."""
    try:
        existed = path.exists()
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not existed:
            path.chmod(0o700)
        elif not path.is_dir():
            raise NotADirectoryError(str(path))
        elif path.stat().st_mode & 0o077:
            log.warning(
                "data_dir_permissions_open",
                path=str(path),
                mode=oct(path.stat().st_mode & 0o777),
                note="the directory holds the index and chunk text; chmod 700 it if it is not meant to be shared",
            )
    except (OSError, ValueError) as exc:
        raise RagError(
            "CONFIG_INVALID",
            f"app.data_dir cannot be used: {type(exc).__name__}.",
            {"field": "app.data_dir", "path": str(path), "reason": type(exc).__name__},
        ) from None
    return path


def _not_allowed(reason: str, path: Path) -> RagError:
    return RagError(
        "PATH_NOT_ALLOWED", f"Path is not allowed ({reason}): {path.name}", {"reason": reason, "path": str(path)}
    )


def _under(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def resolve_under_roots(path: Path, roots: Iterable[Path]) -> Path:
    """Require the resolved path to sit under one of ``roots`` BEFORE looking at whether it exists.

    The roots check runs on the non-strict resolve (symlinks are followed), so a path outside the roots answers
    ``PATH_NOT_ALLOWED`` whether or not it exists (no filesystem probe). Only a path inside the roots can be
    ``NOT_FOUND``.
    """
    try:
        loose = Path(path).resolve(strict=False)
    except (OSError, RuntimeError, ValueError):  # ValueError: embedded NUL byte; RuntimeError: symlink loop
        raise _not_allowed("unresolvable", Path(path)) from None
    for root in roots:
        try:
            inside = _under(loose, Path(root).resolve())
        except (OSError, RuntimeError, ValueError):
            continue
        if inside:
            try:
                return Path(path).resolve(strict=True)
            except FileNotFoundError:
                raise RagError("NOT_FOUND", f"Path does not exist: {Path(path).name}", {"path": str(path)}) from None
            except (OSError, RuntimeError, ValueError):
                raise _not_allowed("unresolvable", Path(path)) from None
    raise _not_allowed("outside allowed roots", Path(path))


def escaping_link(path: Path, trusted_root: Path) -> RagError | None:
    """A typed file that is a symlink pointing outside ``trusted_root``: the same failure a directory walk reports.

    Without this a named link was judged by where it points (its target's directory became the root), so the same
    link gave ``UNSUPPORTED_FORMAT`` or was read when typed alone, and ``PATH_NOT_ALLOWED`` inside a directory.
    """
    try:
        if not Path(path).is_symlink():
            return None
        target = Path(path).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None  # a broken or looping link: the normal resolution reports it
    if target.is_dir() or _under(target, Path(trusted_root).resolve()):
        return None  # a typed directory link is followed, as before
    return _not_allowed("symlink escapes root", Path(path))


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

    try:
        if top.is_file():
            target = top.resolve()
            if not _under(target, root):
                return [], [_not_allowed("symlink escapes root" if top.is_symlink() else "outside root", top)]
            return [target], []
        base = top.resolve()
    except (OSError, RuntimeError, ValueError):
        return [], [_not_allowed("unreadable path", top)]
    seen: set[Path] = set()

    def visit(entry: Path) -> None:
        rel = entry.relative_to(base).as_posix()
        if _matches(cfg.exclude_globs, rel):
            return
        if entry.is_dir():
            if entry.is_symlink():
                target = entry.resolve()
                if not _under(target, root):
                    failures.append(_not_allowed("symlink escapes root", entry))
                    return
                if not cfg.follow_symlinks:
                    return
            if cfg.recursive:
                walk(entry)
        elif entry.is_file() or entry.is_symlink():
            if not _matches(cfg.include_globs, rel):
                return
            resolved_target = admit(entry)
            if resolved_target is not None:
                files.append(resolved_target)

    def walk(directory: Path) -> None:
        try:
            real = directory.resolve()
            if real in seen:
                return
            seen.add(real)
            entries = sorted(directory.iterdir(), key=lambda p: p.name)
        except (OSError, RuntimeError, ValueError):  # one unreadable directory must not abort the run
            failures.append(_not_allowed("unreadable directory", directory))
            return
        for entry in entries:
            try:  # stat() of an entry fails inside a mode-0444 directory: every OSError is a per-path failure
                visit(entry)
            except (OSError, RuntimeError, ValueError):
                failures.append(_not_allowed("unreadable path", entry))

    walk(base)
    return sorted(set(files)), failures


__all__ = [
    "check_no_overlap",
    "discover_files",
    "ensure_data_dir",
    "escaping_link",
    "resolve_under_roots",
]
