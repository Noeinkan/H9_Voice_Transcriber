"""Suggest meeting boundaries and save reviewable transcript timing data.

This module uses only the standard library (plus the stdlib-only
`atomic_file`) so the desktop window can read the proposal without loading
the transcription models.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import atomic_file

MIN_GAP_MS = 5_000
MIN_MEETING_MS = 5 * 60_000
MAX_SUGGESTIONS = 8
# The recorder left running between two meetings in a room.
LONG_SILENCE_MS = 3 * 60_000
# How far either side of a pause to look for "bye" and "hello".
FAREWELL_WINDOW_MS = 45_000
GREETING_WINDOW_MS = 60_000

# Back-to-back calls hang up and dial in within seconds, so the length of the
# pause says little; ordinary meetings have 30 s silences in mid-sentence. What
# marks a break is people saying goodbye, then hello.
_FAREWELL = re.compile(
    r"\b(bye|goodbye|cheers|take care|speak (to you )?soon|talk (to you )?soon"
    r"|see you|catch you later|have a (good|nice|great|lovely)"
    r"|thanks?,? (everyone|everybody|all|guys)|thank you,? (all|everyone|everybody|guys)"
    r"|thanks for your time|ciao|arrivederci|a dopo|buona giornata|buon lavoro"
    r"|ci sentiamo)\b", re.IGNORECASE)
_GREETING = re.compile(
    r"\b(hello|hi|good (morning|afternoon)|morning (all|everyone)|can you hear me"
    r"|how are you|how's it going|thanks? (you )?for joining|welcome|buongiorno"
    r"|mi senti)\b", re.IGNORECASE)


def clock(milliseconds: int) -> str:
    seconds = max(0, milliseconds // 1000)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def proposal_path(transcript: Path) -> Path:
    return transcript.with_suffix(".meetings.json")


def suggest(units: list[dict]) -> list[dict]:
    """Pauses where people say goodbye before or hello after (or the recorder
    sat in silence for minutes). A pause alone is not a meeting break."""
    if len(units) < 2:
        return []
    candidates = []
    for index in range(1, len(units)):
        before, after = units[index - 1], units[index]
        gap = after["start_ms"] - before["end_ms"]
        if gap < MIN_GAP_MS:
            continue
        said_before = " ".join(u["text"] for u in units[:index]
                               if u["end_ms"] >= before["end_ms"] - FAREWELL_WINDOW_MS)
        said_after = " ".join(u["text"] for u in units[index:]
                              if u["start_ms"] <= after["start_ms"] + GREETING_WINDOW_MS)
        farewell = _FAREWELL.search(said_before)
        greeting = _GREETING.search(said_after)
        long_silence = gap >= LONG_SILENCE_MS
        if not (farewell or greeting or long_silence):
            continue
        before_voices = {u["speaker"] for u in units[:index]
                         if u.get("speaker") and u["end_ms"] >= before["end_ms"] - 120_000}
        after_voices = {u["speaker"] for u in units[index:]
                        if u.get("speaker") and u["start_ms"] <= after["start_ms"] + 120_000}
        changed = bool(before_voices and after_voices and not before_voices & after_voices)
        candidates.append({
            "index": index, "at_ms": after["start_ms"], "gap_ms": gap,
            "voice_change": changed,
            "farewell": farewell.group(0) if farewell else "",
            "greeting": greeting.group(0) if greeting else "",
            # "Hello" alone also turns up when a connection drops mid-meeting,
            # so only a goodbye (or minutes of silence) is ticked for the user.
            "default": bool(farewell) or long_silence,
            "score": (3 if farewell else 0) + (2 if greeting else 0)
                     + (3 if long_silence else 0) + (1 if changed else 0),
        })

    # Prefer the strongest breaks when several occur close together.
    candidates.sort(key=lambda c: (c["score"], c["gap_ms"]), reverse=True)
    chosen = []
    for candidate in candidates:
        at = candidate["at_ms"]
        if at - units[0]["start_ms"] < MIN_MEETING_MS:
            continue
        if units[-1]["end_ms"] - at < MIN_MEETING_MS:
            continue
        if all(abs(at - other["at_ms"]) >= MIN_MEETING_MS for other in chosen):
            chosen.append(candidate)
            if len(chosen) == MAX_SUGGESTIONS:
                break
    return sorted(chosen, key=lambda c: c["index"])


def save(transcript: Path, units: list[dict], timestamps: bool,
         silence_note_ms: int) -> int:
    candidates = suggest(units)
    path = proposal_path(transcript)
    if not candidates:
        path.unlink(missing_ok=True)
        return 0
    data = {"version": 1, "source": transcript.name, "timestamps": timestamps,
            "silence_note_ms": silence_note_ms, "units": units,
            "candidates": candidates}
    atomic_file.write_text(path, json.dumps(data, ensure_ascii=False))
    return len(candidates)


def render(units: list[dict], timestamps: bool, silence_note_ms: int) -> str:
    blocks = []
    previous = None
    for unit in units:
        gap = unit["start_ms"] - previous["end_ms"] if previous else 0
        if previous and silence_note_ms and gap >= silence_note_ms:
            span = f"{gap / 60_000:.0f} min" if gap >= 90_000 else f"{gap // 1000} s"
            prefix = f"[{clock(previous['end_ms'])}] " if timestamps else ""
            blocks.append(f"{prefix}--- {span} without speech ---")
        elif previous and unit.get("speaker") and unit["speaker"] == previous.get("speaker"):
            # Same as diarization.write_turns: one paragraph per change of speaker.
            blocks[-1] += " " + unit["text"].strip()
            previous = unit
            continue
        prefix = f"[{clock(unit['start_ms'])}] " if timestamps else ""
        speaker = f"{unit['speaker']}: " if unit.get("speaker") else ""
        blocks.append(f"{prefix}{speaker}{unit['text'].strip()}")
        previous = unit
    return "\n\n".join(blocks) + ("\n" if blocks else "")
