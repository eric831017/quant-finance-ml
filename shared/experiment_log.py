"""Experiment logger.

A deliberately tiny tool. The point is to force you to articulate three things
every time you change a parameter:

1. what    — what did you change (e.g. "vol_mult: 2.0 -> 1.5")
2. why     — why did you change it (hypothesis, hunch, reaction to last run)
3. observed — what did you actually see (filled in after the run)

Every call appends a Markdown entry to the NOTES.md of the *calling notebook's
folder*, and prints the same entry inline so the cell output preserves evidence.

Zero external dependencies. Do not "improve" this with MLflow / W&B — the
friction is the point.

TODO (week 2): optional auto git commit after each log_change call.
"""

from __future__ import annotations

import inspect
from datetime import datetime
from pathlib import Path
from typing import Optional


def _resolve_notes_path(explicit_path: Optional[Path]) -> Path:
    """Find the NOTES.md to append to.

    Priority:
    1. Explicit path argument (used in tests / advanced cases).
    2. The folder containing the file that called log_change(). For Jupyter
       notebooks, the kernel CWD is the notebook's folder, so we fall back to
       Path.cwd() when the caller frame has no real file (e.g. <ipython-input>).
    """
    if explicit_path is not None:
        return Path(explicit_path)

    # Walk up the call stack to find the first frame outside this module.
    here = Path(__file__).resolve()
    frame = inspect.currentframe()
    caller_dir: Optional[Path] = None
    while frame is not None:
        filename = frame.f_code.co_filename
        try:
            f = Path(filename).resolve()
        except (OSError, ValueError):
            f = None
        if f is not None and f != here and f.exists():
            caller_dir = f.parent
            break
        frame = frame.f_back

    if caller_dir is None:
        # Notebook case — caller filename is something like "<ipython-input-...>".
        caller_dir = Path.cwd()

    return caller_dir / "NOTES.md"


def _format_entry(what: str, why: str, observed: Optional[str]) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    observed_block = observed.strip() if observed else "_(pending — fill in after the run)_"
    return (
        f"\n### {ts}\n"
        f"- **what:** {what.strip()}\n"
        f"- **why:** {why.strip()}\n"
        f"- **observed:** {observed_block}\n"
    )


def log_change(
    what: str,
    why: str,
    observed: Optional[str] = None,
    *,
    notes_path: Optional[Path] = None,
    silent: bool = False,
) -> str:
    """Append an experiment entry to NOTES.md and echo it inline.

    Parameters
    ----------
    what : str
        Concrete change. Required, non-empty. Example: "vol_mult 2.0 -> 1.5".
    why : str
        Reasoning behind the change. Required, non-empty.
        Example: "yesterday's run showed too few labels in low-vol regime".
    observed : str, optional
        What you saw after running. Leave None on the pre-run call, then make
        a second call with the same `what` (and `observed` filled) afterwards
        — or simply add a new entry with the result.
    notes_path : Path, optional
        Override target file. Default: NOTES.md in the calling file's folder.
    silent : bool
        If True, do not print to stdout. Default False.

    Returns
    -------
    str
        The Markdown entry that was appended.
    """
    if not isinstance(what, str) or not what.strip():
        raise ValueError("log_change: `what` is required and must be a non-empty string.")
    if not isinstance(why, str) or not why.strip():
        raise ValueError("log_change: `why` is required and must be a non-empty string.")

    target = _resolve_notes_path(notes_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        # If a notebook is run from a folder without a pre-seeded NOTES.md,
        # bootstrap a minimal one so the append is well-formed.
        target.write_text(
            "# Experiment Log\n\n"
            "_Auto-created by log_change(). Edit the header manually to add learning goals._\n\n"
            "---\n",
            encoding="utf-8",
        )

    entry = _format_entry(what, why, observed)
    with target.open("a", encoding="utf-8") as f:
        f.write(entry)

    if not silent:
        print(entry.rstrip())

    return entry
