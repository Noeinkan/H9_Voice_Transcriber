"""Keep a recording's finished work on disk until its transcript is written.

A run cut short - power cut, flat battery, the Stop button, a crash - used to
lose everything done on the file in progress. Now, under `_work/<stem>/`:

- `checkpoint.json`: the recording (size, date) and the settings the work was
  done with. Any difference and the folder is wiped: work made with another
  model setting, language or glossary must not leak into the new transcript.
- `parts.json` + `audio/`: the 30-minute pieces of a long recording, listed
  only once ffmpeg has finished cutting them all.
- `partNNN.json`: Whisper's segments and word timings for each finished piece.
- `result.json`: the whole file's segments and words, saved before speaker
  identification, so a stop there redoes only that step and not Whisper.

`transcribe_one` removes the folder once the transcript and its sidecar are
on disk. Everything is written through `atomic_file`, so a power cut never
leaves a half-written checkpoint that would be read back as complete.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import atomic_file

VERSION = 1


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class Checkpoint:
    def __init__(self, folder: Path, source: Path, settings: dict) -> None:
        stat = source.stat()
        self.folder = folder
        self.key = {"version": VERSION, "source": source.name, "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns, **settings}

    def open(self) -> bool:
        """True when the folder holds work made from this recording with these
        settings; otherwise it is emptied and stamped for a fresh start."""
        if _read(self.folder / "checkpoint.json") == self.key:
            return True
        self.remove()
        self.folder.mkdir(parents=True, exist_ok=True)
        atomic_file.write_text(self.folder / "checkpoint.json", json.dumps(self.key))
        return False

    def remove(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)

    # --- the 30-minute pieces ------------------------------------------------

    @property
    def audio_dir(self) -> Path:
        return self.folder / "audio"

    def load_parts(self) -> list[tuple[Path, float]] | None:
        listed = _read(self.folder / "parts.json")
        if not listed:
            return None
        parts = [(self.audio_dir / name, seconds) for name, seconds in listed]
        return parts if all(path.is_file() for path, _ in parts) else None

    def save_parts(self, parts: list[tuple[Path, float]]) -> None:
        atomic_file.write_text(self.folder / "parts.json",
                               json.dumps([[path.name, seconds] for path, seconds in parts]))

    def load_part(self, index: int) -> tuple[list, list[dict]] | None:
        data = _read(self.folder / f"part{index:03d}.json")
        return (data["segments"], data["words"]) if data else None

    def save_part(self, index: int, segments: list, words: list[dict]) -> None:
        self._save(f"part{index:03d}.json", segments, words)

    # --- the whole file, before speaker identification -----------------------

    def load_result(self) -> tuple[list, list[dict]] | None:
        data = _read(self.folder / "result.json")
        return (data["segments"], data["words"]) if data else None

    def save_result(self, segments: list, words: list[dict]) -> None:
        self._save("result.json", segments, words)

    def _save(self, name: str, segments: list, words: list[dict]) -> None:
        """`segments` are (start_ms, end_ms, text) triples."""
        data = {"segments": [list(segment) for segment in segments], "words": words}
        atomic_file.write_text(self.folder / name, json.dumps(data, ensure_ascii=False))
