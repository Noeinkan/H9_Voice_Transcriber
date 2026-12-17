"""Batch-transcribe M4A files from input/ to plain TXT in output/."""

from __future__ import annotations

import datetime
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("BUZZ_REDUCE_GPU_MEMORY", "true")

# Importing buzz.cuda_setup first ensures Buzz's CUDA allocator patches are in
# place before faster_whisper constructs its WhisperModel.
from buzz import cuda_setup  # noqa: F401

# IMPORTANT: do NOT import from buzz.transcriber.* at module load time.
# Any import from that subpackage (e.g. Segment, OutputFormat, write_output)
# transitively loads the full OpenAI Whisper package, which conflicts with
# faster_whisper's CUDA init on some driver/GPU combos (RTX 5060 / CUDA 12.9)
# and causes a 0xC0000005 native segfault when the model is later constructed.
# We define a local Segment below and use a local _write_txt for output.


from dataclasses import dataclass

import atomic_file
import checkpoint
import meeting_split


@dataclass
class Segment:
    start: int  # start time in ms
    end: int  # end time in ms
    text: str
    translation: str = ""

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
WORK_DIR = ROOT / "_work"
LOG_FILE = ROOT / "transcripts.log"
MODEL_DIR = ROOT / "models" / "large-v3"

SEGMENT_SECONDS = 30 * 60
AUDIO_SUFFIXES = (".m4a", ".mp3", ".wav", ".mp4", ".aac", ".flac", ".ogg",
                  ".opus", ".wma", ".mov", ".mkv", ".webm")
HF_BASE = "https://huggingface.co/Systran/faster-whisper-large-v3/resolve/main"
SMALL_FILES = ("config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json")
MODEL_BIN = "model.bin"
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MB
PARAGRAPH_SPLIT_MS = int(os.getenv("BUZZ_PARAGRAPH_SPLIT_TIME", "1500"))

# Drop whole segments that are only Whisper noise markers (output readability only).
_HALLUCINATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\(music\)$", re.IGNORECASE),
    re.compile(r"^\[music\]$", re.IGNORECASE),
    re.compile(r"^\[BLANK_AUDIO\]$", re.IGNORECASE),
    re.compile(r"^\[applause\]$", re.IGNORECASE),
    re.compile(r"^\[laughter\]$", re.IGNORECASE),
    re.compile(r"^\[silence\]$", re.IGNORECASE),
    re.compile(r"^\(speaking in .+ language\)$", re.IGNORECASE),
    re.compile(r"^\.\.\.$"),
)


def _is_hallucination(text: str) -> bool:
    return any(pattern.match(text) for pattern in _HALLUCINATION_PATTERNS)


def _env_flag(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() not in ("0", "false", "no", "off")


# Speaker labelling is on by default: <name>.txt comes out split into
# Person 1 / Person 2 turns. Switch it off with `run.bat --no-speakers`, or
# H9_DIARIZE=0, and the transcript is one unbroken block instead.
# H9_SPEAKERS pins the number of people in the room (2 for an interview);
# left unset, the clustering works it out on its own.
DIARIZE = _env_flag("H9_DIARIZE", default=True)
NUM_SPEAKERS = int(os.getenv("H9_SPEAKERS") or 0) or None
# Every speaker turn (or paragraph, without speaker labels) opens on its
# position in the recording, `[mm:ss]` or `[h:mm:ss]`.
TURN_TIMESTAMPS = _env_flag("H9_TIMESTAMPS", default=True)
# A silence this long (a break, dead air) gets its own line in the transcript,
# "--- 8 min without speech ---". 0 switches the line off.
SILENCE_NOTE_MS = int(float(os.getenv("H9_SILENCE_SECONDS", "60")) * 1000)

# The desktop window sets H9_PROGRESS so it can draw a live position inside the
# recording. These lines go to stdout only - never to transcripts.log - and the
# batch path leaves the variable unset, so its console output is unchanged.
EMIT_PROGRESS = _env_flag("H9_PROGRESS", default=False)


def emit_progress(fraction: float) -> None:
    percent = max(0.0, min(1.0, fraction)) * 100
    if EMIT_PROGRESS:
        print(f"@progress {percent:.1f}", flush=True)


def _clock(milliseconds: int) -> str:
    """`mm:ss`, or `h:mm:ss` past the hour: same as diarization.format_time."""
    hours, rest = divmod(max(int(milliseconds) // 1000, 0), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def _silence_line(start_ms: int, gap_ms: int) -> str:
    """Same wording as diarization.silence_note, which can't be imported here."""
    minutes = gap_ms / 60000
    span = f"{minutes:.0f} min" if minutes >= 1.5 else f"{gap_ms // 1000} s"
    prefix = f"[{_clock(start_ms)}] " if TURN_TIMESTAMPS else ""
    return f"{prefix}--- {span} without speech ---"


def _write_txt(path: Path, segments: list) -> None:
    """Write segments to a .txt file, mirroring Buzz's TXT format.

    Joins segment texts with single spaces and inserts blank lines when the
    gap between consecutive segments exceeds PARAGRAPH_SPLIT_MS.
    """
    parts: list[str] = []
    previous_end: int | None = None
    for segment in segments:
        text = segment.text.strip()
        if not text or _is_hallucination(text):
            continue
        gap = 0 if previous_end is None else segment.start - previous_end
        new_paragraph = previous_end is None or gap > PARAGRAPH_SPLIT_MS
        if new_paragraph and previous_end is not None:
            parts.append("\n\n")
        if previous_end is not None and SILENCE_NOTE_MS and gap >= SILENCE_NOTE_MS:
            parts.append(_silence_line(previous_end, gap) + "\n\n")
        if new_paragraph and TURN_TIMESTAMPS:
            parts.append(f"[{_clock(segment.start)}] ")
        parts.append(text + " ")
        previous_end = segment.end
    atomic_file.write_text(path, "".join(parts))


def log(message: str) -> None:
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def model_is_ready(model_dir: Path = MODEL_DIR) -> bool:
    model_bin = model_dir / MODEL_BIN
    return model_bin.is_file() and model_bin.stat().st_size > 500_000_000


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "H9-Voice-Transcriber/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    dest.write_bytes(data)
    log(f"  saved {dest.name} ({len(data) / 1024:.0f} KB)")


def _download_large_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    downloaded = partial.stat().st_size if partial.is_file() else 0

    headers = {"User-Agent": "H9-Voice-Transcriber/1.0"}
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"
        log(f"  resuming {MODEL_BIN} from {downloaded / 1e9:.2f} GB")

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length", 0))
        if response.status == 206 and downloaded > 0:
            total += downloaded
        elif downloaded > 0 and response.status == 200:
            downloaded = 0
            partial.unlink(missing_ok=True)

        mode = "ab" if downloaded > 0 else "wb"
        last_logged = downloaded
        with partial.open(mode) as handle:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if downloaded - last_logged >= 100 * 1024 * 1024:
                    if total:
                        log(f"  {downloaded / 1e9:.2f} / {total / 1e9:.2f} GB ({downloaded * 100 / total:.0f}%)")
                    else:
                        log(f"  {downloaded / 1e9:.2f} GB downloaded")
                    last_logged = downloaded

    partial.replace(dest)
    log(f"  saved {MODEL_BIN} ({dest.stat().st_size / 1e9:.2f} GB)")


def download_model(model_dir: Path = MODEL_DIR) -> Path:
    if model_is_ready(model_dir):
        size_gb = (model_dir / MODEL_BIN).stat().st_size / (1024**3)
        log(f"Model already present ({size_gb:.1f} GB)")
        return model_dir

    log("Downloading large-v3 model files into models/large-v3/")
    log("model.bin is ~3 GB — progress updates every 100 MB.")

    for name in SMALL_FILES:
        dest = model_dir / name
        if dest.is_file() and dest.stat().st_size > 0:
            log(f"  skip {name} (already exists)")
            continue
        log(f"  downloading {name}...")
        _download_file(f"{HF_BASE}/{name}", dest)

    model_bin = model_dir / MODEL_BIN
    if not model_is_ready(model_dir):
        log(f"  downloading {MODEL_BIN}...")
        try:
            _download_large_file(f"{HF_BASE}/{MODEL_BIN}", model_bin)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Download failed (HTTP {exc.code}): {exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Download failed: {exc.reason}") from exc

    if not model_is_ready(model_dir):
        raise RuntimeError("model.bin is missing or incomplete after download")

    size_gb = model_bin.stat().st_size / (1024**3)
    log(f"Model ready at {model_dir} ({size_gb:.1f} GB)")
    return model_dir


def ensure_model() -> Path:
    return download_model(MODEL_DIR)


def run_ffmpeg(args: list[str]) -> None:
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-y", *args],
        capture_output=True,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffmpeg failed")


def probe_duration_seconds(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffprobe failed")
    return float(result.stdout.strip())


def split_audio(source: Path, dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    pattern = dest_dir / f"{source.stem}_part%03d{source.suffix}"
    run_ffmpeg(
        [
            "-i",
            str(source),
            "-f",
            "segment",
            "-segment_time",
            str(SEGMENT_SECONDS),
            "-c",
            "copy",
            "-reset_timestamps",
            "1",
            str(pattern),
        ]
    )
    parts = sorted(dest_dir.glob(f"{source.stem}_part*{source.suffix}"))
    if not parts:
        raise RuntimeError(f"No segments created for {source.name}")
    return parts


def _load_model(model_dir: Path):
    import faster_whisper
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Loading model on {device} (compute_type={COMPUTE_TYPE})...")
    try:
        model = faster_whisper.WhisperModel(
            str(model_dir),
            device=device,
            compute_type=COMPUTE_TYPE,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load Whisper model on {device}: {exc}. "
            "If the process crashes with 0xC0000005, try H9_COMPUTE_TYPE=int8."
        ) from exc
    log(f"Model loaded on {device}")
    return model


# H9_BATCH > 0 decodes that many 30-second chunks at once: ~3x faster on an
# 8 GB GPU, but it drops some short cross-talk ("sorry, go on") and merges
# lines into longer blocks. 0 keeps the one-chunk-at-a-time decoder.
WHISPER_BATCH = int(os.getenv("H9_BATCH", "0"))
_PIPELINE = None

COMPUTE_TYPE = os.getenv("H9_COMPUTE_TYPE") or "int8"
BEAM_SIZE = int(os.getenv("H9_BEAM_SIZE", "5"))
VAD_FILTER = _env_flag("H9_VAD", default=True)

# H9_LANGUAGE: "auto" detects the language of every segment, so a meeting that
# switches between Italian and English keeps each part in its own language.
# A fixed code ("en", "it") forces that language on the whole file: Whisper
# then translates or garbles the other one instead of transcribing it.
LANGUAGE = os.getenv("H9_LANGUAGE", "auto").strip().lower() or "auto"


def _language_options() -> dict:
    if LANGUAGE == "auto":
        return dict(language=None, multilingual=True)
    return dict(language=LANGUAGE, multilingual=False)


def _batched(model):
    global _PIPELINE
    if _PIPELINE is None or _PIPELINE.model is not model:
        import faster_whisper

        _PIPELINE = faster_whisper.BatchedInferencePipeline(model=model)
    return _PIPELINE


def transcribe_file(
    audio_path: Path, model, want_words: bool = False, progress=None,
    hotwords: str | None = None,
) -> tuple[list[Segment], list[dict]]:
    """Transcribe one audio file.

    Returns the segments and, when `want_words` is set, one entry per word
    with its own start/end in seconds. Those word times are what let the
    speaker labels land on the right side of a fast exchange, so they are
    only computed when we are about to diarize.

    `progress`, when given, is called with the number of seconds of this file
    that have been decoded so far. Whisper yields segments lazily, so this is
    the only place that knows how far along a long recording is.
    """
    log(f"  transcribing {audio_path.name}...")
    common = dict(
        **_language_options(),
        task="transcribe",
        beam_size=BEAM_SIZE,
        no_speech_threshold=0.6,
        word_timestamps=want_words,
        hotwords=hotwords,
    )
    if WHISPER_BATCH > 0:
        # Batched mode always cuts the audio at the voice detector's pauses.
        whisper_segments, _info = _batched(model).transcribe(
            str(audio_path), batch_size=WHISPER_BATCH, **common
        )
    else:
        whisper_segments, _info = model.transcribe(
            str(audio_path),
            vad_filter=VAD_FILTER,
            condition_on_previous_text=False,
            **common,
        )

    segments: list[Segment] = []
    words: list[dict] = []
    for segment in whisper_segments:
        if progress is not None:
            progress(segment.end)
        segments.append(
            Segment(
                start=int(segment.start * 1000),
                end=int(segment.end * 1000),
                text=segment.text,
            )
        )
        if not want_words or _is_hallucination(segment.text.strip()):
            continue
        for word in segment.words or []:
            text = word.word.strip()
            if text and word.start is not None and word.end is not None:
                words.append({"text": text, "start": word.start, "end": word.end})
    return segments, words


# A labelled transcript opens on its first turn's tag, so one line tells it
# apart from a plain one. `[mm:ss] ` / `[h:mm:ss] ` when H9_TIMESTAMPS is on.
# Matches the current header line (`Person 1` alone) and the older inline
# `Person 1: text`, so transcripts written before the layout change still skip.
_LABELLED_FIRST_LINE = re.compile(r"^(?:\[\d+:\d{2}(?::\d{2})?\] )?Person \d+(?:: |\s*$)")


def is_labelled(output: Path) -> bool:
    """True when `output` came from the speaker labeller, not `_write_txt`."""
    try:
        with output.open(encoding="utf-8") as handle:
            return bool(_LABELLED_FIRST_LINE.match(handle.readline()))
    except OSError:
        return False


# File names (in input/) to transcribe again even when their transcript is up
# to date, separated by "|", which Windows never allows in a file name. The
# window's "Transcribe again" sets it; H9_FORCE does the same for every file.
REDO = {name for name in os.getenv("H9_REDO", "").split("|") if name}


def should_skip(source: Path, output: Path) -> bool:
    if _env_flag("H9_FORCE", default=False) or source.name in REDO:
        return False
    if not (output.exists() and output.stat().st_mtime >= source.stat().st_mtime):
        return False
    glossary = source.with_name(source.name + ".terms.txt")
    if glossary.exists() and glossary.stat().st_mtime > output.stat().st_mtime:
        return False
    # A transcript written before labelling was switched on carries no tags,
    # and the word timings the labeller needs were never stored anywhere, so
    # the audio has to go through Whisper again to get them.
    return not DIARIZE or is_labelled(output)


def label_speakers(source: Path, words: list[dict], output: Path) -> list[dict] | None:
    """Rewrite the transcript with every turn tagged Person 1, 2, ...

    Replaces the plain transcript `transcribe_one` has already written. That
    one stays on disk untouched whenever labelling bails out below, so a
    failure here still leaves a readable file rather than nothing.
    """
    import faster_whisper

    import diarization
    import voice_id

    if not words:
        log("  no word timings available; skipping speaker labels")
        return

    log("  identifying speakers (first run downloads the NeMo models)...")
    waveform = faster_whisper.decode_audio(
        str(source), sampling_rate=diarization.SAMPLE_RATE
    )
    # diarization.py patches NeMo so a 3-hour recording peaks under 4 GiB of
    # VRAM; the CPU retry below is only a safety net.
    device = diarization.default_device()
    speech = diarization.speech_regions(words)
    try:
        speaker_ts = diarization.diarize_waveform(
            waveform, num_speakers=NUM_SPEAKERS, device=device, speech=speech
        )
    except Exception as exc:
        import torch

        if device != "cuda" or not isinstance(exc, torch.cuda.OutOfMemoryError):
            raise
        log("  GPU memory exhausted during speaker identification; retrying on CPU")
        diarization.release()
        speaker_ts = diarization.diarize_waveform(
            waveform, num_speakers=NUM_SPEAKERS, device="cpu", speech=speech
        )
        device = "cpu"
    if not speaker_ts:
        log("  the diarizer found no speech; skipping speaker labels")
        return
    if diarization.regrouped:
        log("  long recording first heard as one voice; regrouped it in a single pass")

    me_cluster, scores = voice_id.identify_me(waveform, speaker_ts, device=device)
    if scores:
        detail = ", ".join(
            f"voice {speaker}: {score:.2f}" for speaker, score in sorted(scores.items())
        )
        verdict = "no clear match" if me_cluster is None else f"you are voice {me_cluster}"
        log(f"  compared with your enrolled sample ({detail}) - {verdict}")
    elif not voice_id.EMBEDDING_FILE.is_file():
        log("  no enrolled voice yet; Person 1 is whoever speaks first")

    labels = diarization.person_labels(speaker_ts, me_cluster)
    turns = diarization.build_turns(
        words, speaker_ts, labels, gap_ms=SILENCE_NOTE_MS,
        break_gap_ms=meeting_split.MIN_GAP_MS)
    diarization.write_turns(output, turns, with_timestamps=TURN_TIMESTAMPS)
    log(f"  {len(labels)} voice(s) over {len(turns)} turns -> {output.name}")
    return turns


def _whisper_settings(hotwords: str | None) -> dict:
    """Everything that changes what Whisper writes. A checkpoint saved under
    other values is thrown away rather than mixed into the new transcript."""
    return {
        "segment_seconds": SEGMENT_SECONDS, "compute_type": COMPUTE_TYPE,
        "beam_size": BEAM_SIZE, "vad": VAD_FILTER, "batch": WHISPER_BATCH,
        "language": LANGUAGE, "words": DIARIZE, "hotwords": hotwords or "",
    }


def _to_triples(segments: list[Segment]) -> list[tuple[int, int, str]]:
    return [(segment.start, segment.end, segment.text) for segment in segments]


def _from_triples(triples: list) -> list[Segment]:
    return [Segment(start=start, end=end, text=text) for start, end, text in triples]


def _audio_parts(source: Path, store: checkpoint.Checkpoint) -> list[tuple[Path, float]]:
    """The 30-minute pieces with their lengths, cut by ffmpeg only once."""
    parts = store.load_parts()
    if parts:
        return parts
    shutil.rmtree(store.audio_dir, ignore_errors=True)
    parts = [(part, probe_duration_seconds(part))
             for part in split_audio(source, store.audio_dir)]
    store.save_parts(parts)
    return parts


def _transcribe_in_parts(
    source: Path, model, duration: float, hotwords: str | None,
    store: checkpoint.Checkpoint,
) -> tuple[list[Segment], list[dict]]:
    parts = _audio_parts(source, store)
    log(f"  split into {len(parts)} segment(s)")
    all_segments: list[Segment] = []
    all_words: list[dict] = []
    offset_ms = 0
    for index, (part, part_seconds) in enumerate(parts, start=1):
        log(f"  segment {index}/{len(parts)}: {part.name}")
        part_offset = offset_ms / 1000
        saved = store.load_part(index)
        if saved:
            log("  already transcribed before the interruption; reusing it")
            segments, words = _from_triples(saved[0]), saved[1]
            emit_progress((part_offset + part_seconds) / duration)
        else:
            segments, words = transcribe_file(
                part, model, want_words=DIARIZE,
                hotwords=hotwords,
                progress=lambda done, base=part_offset: emit_progress(
                    (base + done) / duration),
            )
            store.save_part(index, _to_triples(segments), words)
        for segment in segments:
            all_segments.append(
                Segment(
                    start=segment.start + offset_ms,
                    end=segment.end + offset_ms,
                    text=segment.text,
                    translation=segment.translation,
                )
            )
        # Word times are per part; shift them onto the full recording's
        # clock, which is the one the diarizer works in.
        for word in words:
            all_words.append(
                {
                    "text": word["text"],
                    "start": word["start"] + part_offset,
                    "end": word["end"] + part_offset,
                }
            )
        offset_ms += int(part_seconds * 1000)
    return all_segments, all_words


def transcribe_one(source: Path, model) -> None:
    output = OUTPUT_DIR / f"{source.stem}.txt"
    if should_skip(source, output):
        log(f"SKIP {source.name} (output is up to date)")
        # Left by a "Transcribe again" that was cut short: the old transcript
        # still stands, so the pieces would only take up disk space.
        shutil.rmtree(WORK_DIR / source.stem, ignore_errors=True)
        return

    meeting_split.proposal_path(output).unlink(missing_ok=True)

    log(f"START {source.name}")
    glossary = source.with_name(source.name + ".terms.txt")
    hotwords = ", ".join(
        term.strip() for line in glossary.read_text(encoding="utf-8-sig").splitlines()
        for term in line.split(",") if term.strip()
    ) if glossary.is_file() else None
    if hotwords:
        log(f"  using glossary ({len(hotwords.split(', '))} terms)")
    duration = probe_duration_seconds(source)
    log(f"  duration: {duration / 60:.1f} min")

    # Work done before a power cut or a stop is kept under _work/ - see
    # checkpoint.py - and picked up here instead of starting over.
    store = checkpoint.Checkpoint(WORK_DIR / source.stem, source,
                                  _whisper_settings(hotwords))
    if store.open():
        log("  picking up the work saved before the last interruption")
    saved = store.load_result()
    if saved:
        log("  the text was already finished; going on from there")
        all_segments, all_words = _from_triples(saved[0]), saved[1]
    else:
        if duration > SEGMENT_SECONDS:
            all_segments, all_words = _transcribe_in_parts(
                source, model, duration, hotwords, store)
        else:
            all_segments, all_words = transcribe_file(
                source, model, want_words=DIARIZE,
                hotwords=hotwords,
                progress=lambda done: emit_progress(done / duration),
            )
        store.save_result(_to_triples(all_segments), all_words)
    shutil.rmtree(store.audio_dir, ignore_errors=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_txt(output, all_segments)
    emit_progress(1.0)
    log(f"DONE  {source.name} -> {output.name}")

    if DIARIZE:
        turns = label_speakers(source, all_words, output)
        units = ([{"start_ms": turn["start_ms"], "end_ms": turn["end_ms"],
                   "speaker": turn["speaker"], "text": turn["text"]}
                  for turn in turns] if turns else [])
    else:
        units = [{"start_ms": segment.start, "end_ms": segment.end,
                  "speaker": "", "text": segment.text.strip()}
                 for segment in all_segments
                 if segment.text.strip() and not _is_hallucination(segment.text.strip())]
    count = meeting_split.save(output, units, TURN_TIMESTAMPS, SILENCE_NOTE_MS)
    if count:
        log(f"  {count} possible meeting break(s) -> review in the desktop window")
    store.remove()


def _drop_stale_work(sources: list[Path]) -> None:
    """A recording taken out of input/ before it finished leaves its saved
    work (a copy of the audio among it) in _work/; nothing would resume it."""
    if not WORK_DIR.is_dir():
        return
    stems = {source.stem for source in sources}
    for folder in WORK_DIR.iterdir():
        if folder.is_dir() and folder.name not in stems:
            shutil.rmtree(folder, ignore_errors=True)


def main() -> int:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sources = sorted(
        (path for path in INPUT_DIR.iterdir()
         if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES),
        key=lambda path: path.name.lower(),
    )
    _drop_stale_work(sources)
    if not sources:
        log("No audio files found in input/. Drop files there and run again.")
        return 0

    try:
        import torch

        if torch.cuda.is_available():
            log(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            log("WARNING: CUDA not available, transcription will use CPU (much slower)")
    except ImportError:
        log("WARNING: torch not installed")

    if DIARIZE:
        pinned = f"{NUM_SPEAKERS} people" if NUM_SPEAKERS else "speaker count auto-detected"
        log(f"Speaker labels ON ({pinned}) -> transcripts tagged Person 1, 2, ...")

    model_dir = ensure_model()

    try:
        model = _load_model(model_dir)
    except RuntimeError as exc:
        log(f"ERROR: {exc}")
        return 1

    from keep_awake import keep_awake

    try:
        with keep_awake():
            for source in sources:
                try:
                    transcribe_one(source, model)
                except Exception as exc:
                    log(f"ERROR {source.name}: {exc}")
                    return 1
    finally:
        if DIARIZE:
            import diarization
            import voice_id

            diarization.release()
            voice_id.release()

    log("All files processed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
