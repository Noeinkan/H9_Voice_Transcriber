"""Write a text file so a power cut leaves either the old file or the new one.

A plain `Path.write_text` truncates the target first and fills it after; if
the PC dies in between, a half-written transcript is left behind with a fresh
date. `transcribe.should_skip` then takes it for finished work and never
redoes it. Here the text goes to `<name>.tmp`, is forced to disk, and only
then takes the real name in one step.

Standard library only: the desktop window imports this through
`meeting_split`, and `tools/build_exe.py` freezes nothing else.
"""

from __future__ import annotations

import os
import time
from pathlib import Path


def write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    temporary = path.with_name(path.name + ".tmp")
    # newline=None, like Path.write_text: "\n" becomes "\r\n" on Windows.
    with open(temporary, "w", encoding=encoding) as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    # An antivirus or the search indexer can hold the target for a moment.
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2)
