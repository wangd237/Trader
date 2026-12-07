"""Fail-Fast runtime data directory resolution for the personal trading platform."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigurationError(ValueError):
    """Raised when required platform runtime configuration (e.g. TRADER_DATA_DIR) is invalid or missing."""


@dataclass(frozen=True)
class PlatformPaths:
    """Resolved runtime directories isolated outside the repository and legacy user cache."""

    root: Path
    db_dir: Path
    db_path: Path
    market_cache_dir: Path
    announcements_dir: Path
    reports_dir: Path
    logs_dir: Path
    backups_dir: Path

    @classmethod
    def from_root(cls, root: Path) -> PlatformPaths:
        resolved = root.resolve()
        db_dir = resolved / "db"
        return cls(
            root=resolved,
            db_dir=db_dir,
            db_path=db_dir / "trader.db",
            market_cache_dir=resolved / "market_cache",
            announcements_dir=resolved / "announcements",
            reports_dir=resolved / "reports",
            logs_dir=resolved / "logs",
            backups_dir=resolved / "backups",
        )

    def ensure_dirs(self) -> PlatformPaths:
        for folder in (
            self.root,
            self.db_dir,
            self.market_cache_dir,
            self.announcements_dir,
            self.reports_dir,
            self.logs_dir,
            self.backups_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)
        return self


def _find_git_roots() -> list[Path]:
    roots: list[Path] = []
    for anchor in (Path(__file__).resolve(), Path.cwd().resolve()):
        for candidate in (anchor, *anchor.parents):
            if (candidate / ".git").exists() and candidate not in roots:
                roots.append(candidate)
                break
    return roots


def _missing_env_message() -> str:
    return (
        "TRADER_DATA_DIR is not configured. Refusing to fall back to the C: user profile "
        r"(e.g. C:\Users\<user>\.tradingagents). "
        r"Configure a dedicated directory outside the repository, e.g. "
        r"`setx TRADER_DATA_DIR E:\Trader_Data` or add `TRADER_DATA_DIR=E:/Trader_Data` to `.env`."
    )


def resolve_data_dir(
    explicit_dir: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Resolve and strictly validate TRADER_DATA_DIR without creating directories at import time."""
    raw = str(explicit_dir) if explicit_dir is not None else os.environ.get("TRADER_DATA_DIR", "")
    raw_stripped = raw.strip()
    if not raw_stripped:
        raise ConfigurationError(_missing_env_message())
    if "\x00" in raw_stripped:
        raise ConfigurationError("TRADER_DATA_DIR contains invalid null bytes.")

    candidate = Path(raw_stripped).expanduser()
    if not candidate.is_absolute():
        raise ConfigurationError(
            f"TRADER_DATA_DIR must be an absolute path, got relative path: {raw_stripped!r}."
        )

    resolved = candidate.resolve(strict=False)

    git_roots = [repo_root.resolve()] if repo_root is not None else _find_git_roots()
    for root in git_roots:
        if resolved == root or resolved.is_relative_to(root):
            raise ConfigurationError(
                f"TRADER_DATA_DIR ({resolved}) must not reside inside the Git repository ({root})."
            )

    legacy_home = (Path.home() / ".tradingagents").resolve(strict=False)
    if resolved == legacy_home or resolved.is_relative_to(legacy_home):
        raise ConfigurationError(
            f"TRADER_DATA_DIR ({resolved}) must not point to legacy user cache ({legacy_home})."
        )

    if resolved.exists() and not resolved.is_dir():
        raise ConfigurationError(
            f"TRADER_DATA_DIR ({resolved}) points to an existing non-directory file."
        )

    return resolved


def resolve_platform_paths(
    explicit_dir: str | Path | None = None,
    *,
    ensure_dirs: bool = True,
    repo_root: Path | None = None,
) -> PlatformPaths:
    """Resolve TRADER_DATA_DIR and optionally initialize all runtime subdirectories."""
    root = resolve_data_dir(explicit_dir=explicit_dir, repo_root=repo_root)
    paths = PlatformPaths.from_root(root)
    if ensure_dirs:
        paths.ensure_dirs()
    return paths
