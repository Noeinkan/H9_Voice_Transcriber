# H9 Voice Transcriber

Offline transcription of long recordings into plain text files, powered by OpenAI Whisper **large-v3** running on your NVIDIA GPU. There is a desktop window for everyday use and a batch file for unattended runs.

![The transcriber window](assets/icon.png)

## Quick start — the desktop app

1. Open the project folder `H9_Voice_Transcriber` in Explorer and double-click **`Create Desktop Shortcut.bat`**. A console opens, prints `Shortcut created: ...`, and waits for a key press. Close it.
2. On your desktop you now have **H9 Voice Transcriber** with a purple microphone icon. Double-click it. The window opens in about a second.
   *If nothing appears the first time:* the shortcut is building the Python environment, which takes 10 minutes or more and shows a console while it works. Leave it alone until the window appears.
3. In the window, click **Add audio…** and pick your recordings, or drop files straight into the `input` folder and click **Refresh**. The queue shows every file, newest modified first, with its size, length, modified date and status. Click a column header to sort; click it again to reverse the order.
4. Click **Start transcription**. The bar under the buttons fills as files complete, and the line beside it says what is happening right now (`Loading the Whisper model…`, `Transcribing <file>`, `Segment 2 of 4`).
   *The very first run downloads the model, about 3 GB.* The status line shows the download in GB; it happens once.
5. When the run finishes, double-click any row marked **Done** to open its transcript, or click **Open output folder** at the bottom right.

Nothing leaves your machine — the model runs locally.

### What the window gives you

| Control | What it does |
|---|---|
| **Add audio…** | Copies the files you pick into `input`. Accepts m4a, mp3, wav, flac, ogg, opus, aac, wma and the common video containers. |
| **Quality** | `Balanced` (default) and `Best` decode one chunk at a time with beam size 5 / 10. `Fast` decodes 8 chunks at once: about 3x quicker, but it misses some short cross-talk and merges lines into longer blocks. |
| **Precision** | `Low VRAM (int8)` is the safe default on a 4 GB card. `Sharper (float16)` is better when you have VRAM to spare. |
| **Speakers** | `Auto` by default: the transcript comes out split into turns tagged `Person 1` / `Person 2`, and the clustering counts the voices itself. Pick `2 people` for an interview when you already know the count — it is more reliable than guessing. `Off` gives one unbroken block of text and skips the extra pass over the audio. See [Telling the voices apart](#telling-the-voices-apart) — including how to make yourself Person 1. |
| **Language** | `Auto` (default) detects the language segment by segment, so a meeting that switches between Italian and English keeps each part in its own language. A sentence that mixes both comes out in one of them. Pick `English` or `Italian` for single-language audio: a fixed language makes Whisper translate or garble anything spoken in the other one. |
| **Glossary...** | Select one audio file and enter uncommon names or technical terms, one per line or comma-separated. Avoid everyday words and repeated terms such as `Lot 1` and `Lot 2`: too many hints can make Whisper repeat or invent words. Saving a glossary marks that recording for transcription again. |
| **Redo files already transcribed** | Off by default: files whose `.txt` is newer than the audio are skipped. Tick it to transcribe **all** of them again; for just one or two, use right-click → **Transcribe again** instead. |
| **Start** | Names the work before you press it — `Transcribe 3 files (1 h 46 min)` — and reads `Nothing new to transcribe` when every file is up to date. During a run the status line adds an estimate (`about 12 min left`) once the pace is known. |
| **Stop** | Kills the transcription and the ffmpeg processes under it. Files already finished keep their transcripts; the file in progress resumes from its last finished 30-minute piece on the next Start. |
| **Show details** | Opens the live log — the same lines that go into `transcripts.log`. It opens by itself if a run fails. |
| **Transcribe again** / **Remove** | Next to *AUDIO QUEUE*; select one or more rows first. *Transcribe again* redoes only those files on the next Start (click again to undo); *Remove* deletes the audio from `input` and keeps the transcript. Both are off while a run is going. |
| Right-click a row | Open transcript · Transcribe again (only the selected files, on the next Start; click again to undo) · Review meeting splits · Edit glossary · Show audio in Explorer · Remove from input folder (also the **Del** key; the transcript in `output` is kept). |

The three or four dots in the top right are readiness checks: **ffmpeg**, **Python env**, **large-v3 model**, and the **GPU name** once it has been queried (a few seconds after opening). Hover a red one to read what is wrong.

### Recordings with several meetings

For a long recording that contains several meetings, transcribe it normally with **Speakers: Auto**. A pause alone does not mark a meeting break: ordinary meetings have 30-second silences mid-sentence, while back-to-back calls often start a few seconds apart. The app looks at pauses of at least five seconds and offers one only where someone says goodbye in the 45 seconds before it ("bye", "cheers", "take care", "thanks everyone", "ciao"…), hello in the minute after it ("hello", "hi", "can you hear me", "buongiorno"…), or the recorder sat in silence for three minutes or more. Breaks with a goodbye or a long silence start ticked; a hello alone (which also happens when a connection drops) starts unticked. Suggestions are at least five minutes apart and from the ends of the recording. A recording with none of these signs is treated as one meeting. They are guesses, so review them against the transcript.

After transcription, a review window shows the suggested times, pause lengths and text on either side. Tick the breaks you want, type a name for each meeting, then choose **Save meeting text files**. The original full transcript stays in `output/`; the named `.txt` files are created beside it. Choose **Later** to keep the suggestions without creating files. To reopen the review, right-click the recording in the queue and choose **Review meeting splits**. The review always applies the current rules to the saved timing data, so older suggestions are refreshed without re-transcribing. Recordings transcribed before meeting splits existed need to be transcribed again to obtain that timing data.

### Watching it work

While a run is going, a waveform panel opens between the buttons and the progress bar. It is not decoration standing in for the real thing — it is the actual recording:

- ffmpeg reads a loudness envelope of the file in the background, so the bars are the shape of that conversation: loud passages tall, pauses flat.
- The bright part behind the playhead is what Whisper has already been through. Because Whisper reports a timestamp for every phrase it produces, the playhead moves continuously rather than jumping between files, and the queue row shows the same figure (`Transcribing 43%`).
- For the second or two before the envelope is ready — and for any file ffmpeg cannot read — the same bars run as a scanning equaliser instead, so the panel is never a dead rectangle.
- The progress bar underneath covers the whole run: finished files plus how far into the current one. A highlight sweeps along it, which is the quickest way to tell a slow file from a hung one.
- The dot beside the status line breathes while work is happening and settles green when the run finishes, amber if you stopped it, red if it failed.

Two seconds after the last file the panel folds away and the window is quiet again.

### Building the standalone .exe (optional)

The desktop shortcut works without this step — it starts `H9 Transcriber.bat`, which opens the same window. If you would rather have a real executable:

1. Open a terminal in the project folder.
2. Run `venv\Scripts\python.exe tools\build_exe.py`. It installs PyInstaller if needed and takes about a minute.
3. You get `dist\H9 Transcriber.exe`, roughly 10 MB.
4. Run **`Create Desktop Shortcut.bat`** again — it now points the desktop icon at the executable instead of the batch file.

Only the window is frozen into the exe. Transcription still runs in `venv`, which is why the file is 10 MB and not several gigabytes — so **keep the exe inside this project folder** and put a shortcut on the desktop rather than a copy of the exe.

## Quick start — the batch file

1. **First time only:** double-click `download_model.bat` and wait for the ~3 GB model (5-15 min).
2. Drop audio files into the `input` folder.
3. Double-click `run.bat`.
4. Collect `.txt` transcripts from the `output` folder.

Progress and errors are appended to `transcripts.log` (per file) and `run.log` (per step in `run.bat`). Watch the live log in another terminal with:

```bat
powershell -Command "Get-Content transcripts.log -Wait"
```

## Telling the voices apart

Every recording is split into `Person 1` and `Person 2` turns instead of one unbroken block of
text. This is **on by default**, in the window and from a terminal alike. It stays fully offline:
the models come from NVIDIA NeMo, download once from NVIDIA's public servers, and need no account,
key or licence.

The window's **Speakers** dropdown starts on `Auto`. From a terminal:

```bat
run.bat                 REM default: work out how many people are talking
run.bat --speakers 2    REM you already know it is a two-person interview
run.bat --no-speakers   REM plain transcript only, skip the labelling pass
```

Pin the number whenever you know it — set **Speakers** to `2 people`, or pass `--speakers 2`. Left
to guess, the clustering sometimes splits one voice into two when the line is noisy or someone
changes tone.

The speaker pass looks for voices exactly where Whisper transcribed words, not where NeMo's own
voice detector hears speech, and a quiet recording (a phone call on speaker) is raised to a normal
level first. On a quiet call that detector heard barely a sixth of the conversation, and every
word outside it went to whoever spoke next.

There is one file per recording, `output\<name>.txt`, and it comes out split into turns:

```text
[00:04] Person 1: So, tell me how the handover went.

[00:09] Person 2: We closed it two weeks late, but the model was clean by then.
```

On recordings longer than about an hour, the voice grouping sometimes hears everyone as one
person. When that happens it is re-done once over the whole recording with a stricter setting
(`transcripts.log` says `regrouped it in a single pass`); it adds a few minutes, only in that case.

With `--no-speakers` that same file is one unbroken block of text instead.

First run is slower: it downloads about 200 MB of models, and on a four-minute clip labelling took
roughly a minute on top of transcription. A recording whose `.txt` has no `Person N` tag on its first
line is transcribed again — the word-level timings the labeller needs were never saved to disk, so
they cannot be recovered from the text.

### Being Person 1 yourself

Out of the box `Person 1` is whoever speaks first, which flips from recording to recording. Record
your own voice once and it stops flipping:

1. In the project folder, double-click **`enroll_voice.bat`**.
2. Wait for the three-second countdown, then talk for 30 seconds — read anything out loud, pauses
   are fine. *If it reports that the audio is silent,* Windows picked the wrong microphone: run
   `enroll_voice.bat --list-devices`, find your microphone's number in the printed list, then run
   `enroll_voice.bat --device 3` with that number.
3. It saves `voice\me.wav` (the sample, so you can play it back and check it) and `voice\me.npy`
   (the fingerprint used for matching). Both stay on this PC and are git-ignored.

From then on, in every recording where you are present, your voice is `Person 1`. Prefer not to use
the microphone? Record a voice memo on your phone and pass the file: `enroll_voice.bat my_voice.m4a`.

When no voice resembles your fingerprint closely enough — you were not in that recording, or the
audio is too poor to judge — `transcripts.log` says so and the labeller falls back to
first-to-speak numbering.

## First-time setup

Both entry points create a Python 3.12 virtual environment and install dependencies automatically. Manual setup:

```bat
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install -U pip
pip install -U torch==2.8.0+cu129 torchaudio==2.8.0+cu129 --index-url https://download.pytorch.org/whl/cu129
pip install nvidia-cublas-cu12==12.9.1.4 nvidia-cuda-cupti-cu12==12.9.79 nvidia-cuda-runtime-cu12==12.9.79 --extra-index-url https://pypi.ngc.nvidia.com
pip install buzz-captions
pip install --force-reinstall torch==2.8.0+cu129 torchaudio==2.8.0+cu129 --index-url https://download.pytorch.org/whl/cu129
```

Note: `buzz-captions` pulls in the CPU PyTorch build. Reinstall the CUDA wheels afterward (last command above).

**Requirements:** Python 3.12, ffmpeg on PATH, NVIDIA GPU with recent drivers.

Verify GPU support:

```bat
venv\Scripts\activate
python -c "import torch, buzz; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## How it works

- Uses **faster-whisper** with the **large-v3** model and reduced GPU memory mode for the RTX 5060 (4 GB VRAM).
- Skips files whose output `.txt` is newer than the source audio, unless `H9_FORCE=1` (the window's "Redo files already transcribed").
- Splits audio longer than 30 minutes into segments before transcribing, then merges the text into one file. This avoids out-of-memory issues on very long recordings.
- **A power cut, a flat battery or Stop loses little.** Each finished 30-minute piece is saved in `_work/<name>/`, and so is the whole text before speaker identification starts. The next run (Start, or `run.bat`) picks up from there: the log says `picking up the work saved before the last interruption`. Change a setting that alters the text (language, beam size, Fast/Accurate, glossary, speaker labels on/off) and the saved work is discarded and the file starts over. The folder is deleted once the transcript is written. Transcripts are written to a `.tmp` file first and renamed when complete, so a crash never leaves a half-written `.txt` that would later be skipped as finished.
- The large-v3 model (~3 GB) is downloaded on first run into `models/large-v3/`; an interrupted download resumes where it stopped.
- The window never imports torch. It starts `transcribe.py` in `venv` as a child process and reads its log, which is why it opens instantly and why **Stop** can kill the work without killing the window.
- With `--speakers`, the audio is diarized **whole**, never in 30-minute pieces: voice clusters only
  mean something inside a single pass, so chunking would make "Person 1" a different person in each
  half. Whisper still transcribes in pieces; only the word timings are stitched back onto the full
  recording's clock. Speaker models are cached in `%USERPROFILE%\.cache\torch\NeMo`.

Environment variables read by `transcribe.py`, all set for you by the window:

| Variable | Default | Meaning |
|---|---|---|
| `H9_BEAM_SIZE` | `5` | Whisper beam size |
| `H9_BATCH` | `0` | Chunks Whisper decodes at once; `8` is the window's Fast preset. `0` = one at a time, the most complete |
| `H9_LANGUAGE` | `auto` | `auto` = detect per segment (mixed Italian/English); or a fixed Whisper code such as `en`, `it` |
| `H9_COMPUTE_TYPE` | `int8` | `int8` or `float16` |
| `H9_VAD` | on | Voice-activity filtering |
| `H9_FORCE` | off | Re-transcribe files that already have an up-to-date `.txt` |
| `H9_REDO` | empty | Re-transcribe only these files from `input/`, names separated by `\|` (what **Transcribe again** sets) |
| `H9_DIARIZE` | **on** | Split `<name>.txt` into Person 1 / Person 2 turns. Set to `0` (`run.bat --no-speakers`) for one unbroken block of text |
| `H9_SPEAKERS` | auto | How many people are in the recording, when you know it |
| `<audio name>.terms.txt` | absent | Optional per-recording glossary beside the audio in `input/`; the window's **Glossary...** button edits it |
| `H9_SILENCE_SECONDS` | `60` | A silence at least this long gets its own line, `--- 8 min without speech ---`; `0` = never |
| `H9_TIMESTAMPS` | on | Prefix every speaker turn (or paragraph, without speaker labels) with `[mm:ss]` |
| `H9_PROGRESS` | off | Print `@progress <percent>` lines on stdout for the window's playhead. They never reach `transcripts.log`, and `run.bat` leaves this unset so its console output is unchanged. |

## Layout

```
gui/            the desktop window (standard library only)
  app.py        layout and wiring
  runner.py     runs transcribe.py as a child process, parses its output
  visualizer.py the waveform panel with the travelling playhead
  waveform.py   reads a loudness envelope out of a file with ffmpeg
  animated.py   the easing progress bar and the breathing status dot
  filelist.py   the queue table
tools/          make_icon.py, build_exe.py, install_shortcut.ps1
transcribe.py   the transcription pipeline
checkpoint.py   keeps finished pieces in _work/ so an interrupted run resumes
atomic_file.py  writes a file whole or not at all
diarization.py  splitting a transcript into speaker turns
voice_id.py     recognising your own voice among those speakers
enroll_voice.py records your 30-second voice sample (enroll_voice.bat)
run.bat         unattended batch run
```

## Troubleshooting

| Problem | Fix |
|---------|-----|
| The desktop icon does nothing | The first launch builds the environment silently for several minutes. If it still does nothing, run `H9 Transcriber.bat` directly from Explorer to see the error. |
| `ffmpeg` chip is red | Install it with `winget install Gyan.FFmpeg`, then close every terminal, open a new one, and start the app again so it picks up the new PATH. |
| CUDA not available | Update NVIDIA drivers, then reinstall the CUDA PyTorch wheels above |
| Out of memory | Set **Precision** to `Low VRAM (int8)` and close other GPU apps. Speaker identification for recordings of 90 minutes or more runs on CPU to avoid GPU memory exhaustion; it can take longer. Shorter recordings retry speaker identification on CPU if CUDA runs out of memory. |
| Slow first run | Model download plus the first GPU compile are one-time costs |
| One person split across `Person 1` and `Person 3` | Re-run with the count pinned: `run.bat --speakers 2` |
| `Person 1` is the other person, not you | Enroll your voice (`enroll_voice.bat`). If you already did, check `transcripts.log`: it prints the match score per voice, and anything under 0.35 means the sample and the recording sound too different — re-record the sample on the device you actually use for interviews |
| The transcript has no `Person 1` tags | Either **Speakers** was set to `Off` (`--no-speakers`), or the diarizer found no speech — `transcripts.log` says which |
