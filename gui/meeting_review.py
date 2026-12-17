"""Review suggested meeting breaks and name the resulting text files."""

from __future__ import annotations

import json
import re
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import meeting_split

from . import theme

_SNIPPET = 105


def _head(text: str) -> str:
    """The first words after the pause."""
    text = " ".join(text.split())
    return text[:_SNIPPET] + ("..." if len(text) > _SNIPPET else "")


def _tail(text: str) -> str:
    """The last words before the pause - where a goodbye would be."""
    text = " ".join(text.split())
    return ("..." if len(text) > _SNIPPET else "") + text[-_SNIPPET:]


def _reason(candidate: dict) -> str:
    gap = candidate["gap_ms"] // 1000
    parts = [f"{gap // 60}m {gap % 60:02d}s pause"]
    if candidate.get("farewell"):
        parts.append(f'"{candidate["farewell"]}" before')
    if candidate.get("greeting"):
        parts.append(f'"{candidate["greeting"]}" after')
    if candidate.get("voice_change"):
        parts.append("voices change")
    return " · ".join(parts)


def show(parent: tk.Misc, transcript: Path) -> tk.Toplevel | None:
    proposal = meeting_split.proposal_path(transcript)
    try:
        data = json.loads(proposal.read_text(encoding="utf-8"))
        units = data["units"]
        # Recomputed rather than read, so recordings transcribed before the
        # rules changed get today's suggestions too.
        candidates = meeting_split.suggest(units)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        messagebox.showerror("Meeting splits", f"Could not read suggestions: {exc}", parent=parent)
        return
    if not candidates:
        messagebox.showinfo("Meeting splits",
                            "No meeting breaks found: nobody says goodbye and then hello, "
                            "so this looks like a single meeting.", parent=parent)
        return

    dialog = tk.Toplevel(parent)
    dialog.title("Review meeting splits - " + transcript.stem)
    dialog.configure(background=theme.BG)
    dialog.geometry("780x680")
    dialog.minsize(620, 480)
    dialog.transient(parent)
    dialog.grab_set()
    frame = ttk.Frame(dialog, padding=18, style="App.TFrame")
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="Suggested meeting breaks", style="H1.TLabel").pack(anchor="w")
    ttk.Label(frame, text="Tick the pauses that separate meetings. Ticked ones are where "
                          "someone says goodbye. The full transcript stays in output.",
              style="Muted.TLabel", wraplength=720).pack(anchor="w", pady=(6, 12))

    canvas = tk.Canvas(frame, highlightthickness=0, background=theme.BG)
    scrollbar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview,
                              style="Vert.Vertical.TScrollbar")
    list_frame = ttk.Frame(canvas, style="App.TFrame")
    list_frame.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=list_frame, anchor="nw", tags="content")
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure("content", width=e.width))
    canvas.configure(yscrollcommand=scrollbar.set)
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    def scroll(event: tk.Event) -> None:
        canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    # bind_all, or the wheel only works over the canvas gaps between labels;
    # safe while the dialog is modal, and dropped when it closes.
    dialog.bind_all("<MouseWheel>", scroll)
    dialog.bind("<Destroy>", lambda e: dialog.unbind_all("<MouseWheel>")
                if e.widget is dialog else None, add="+")

    selected = []
    for candidate in candidates:
        index = candidate["index"]
        variable = tk.BooleanVar(value=candidate.get("default", False))
        selected.append(variable)
        card = ttk.Frame(list_frame, padding=(12, 10), style="Card.TFrame")
        card.pack(fill="x", pady=(0, 8))
        ttk.Checkbutton(card, variable=variable, style="Card.TCheckbutton",
                        text=f"Start next meeting at {meeting_split.clock(candidate['at_ms'])}"
                             f"   ({_reason(candidate)})").pack(anchor="w")
        for label, text in (("Before:  ", _tail(units[index - 1]["text"])),
                            ("After:     ", _head(units[index]["text"]))):
            tk.Label(card, text=label + text, wraplength=680, justify="left",
                     background=theme.SURFACE, foreground=theme.TEXT,
                     font=(theme.FONT, 9)).pack(anchor="w", padx=(26, 0), pady=(2, 0))

    footer = ttk.Frame(dialog, padding=(18, 8, 18, 18), style="App.TFrame")
    footer.pack(fill="x")
    ttk.Label(footer, text="File names (without .txt)", style="Body.TLabel").pack(anchor="w")
    names_frame = ttk.Frame(footer, style="App.TFrame")
    names_frame.pack(fill="x", pady=(6, 12))
    entries: list[tk.StringVar] = []

    def rebuild(*_args) -> None:
        previous = [v.get() for v in entries]
        for child in names_frame.winfo_children():
            child.destroy()
        entries.clear()
        count = 1 + sum(v.get() for v in selected)
        for number in range(count):
            ttk.Label(names_frame, text=f"Meeting {number + 1}", style="Muted.TLabel").grid(
                row=number, column=0, sticky="w", pady=2)
            name = previous[number] if number < len(previous) else f"{transcript.stem} - Meeting {number + 1}"
            variable = tk.StringVar(value=name)
            entries.append(variable)
            tk.Entry(names_frame, textvariable=variable, width=65, relief="flat",
                     background=theme.SURFACE_ALT, foreground=theme.TEXT,
                     insertbackground=theme.TEXT, highlightthickness=1,
                     highlightbackground=theme.BORDER, highlightcolor=theme.ACCENT,
                     font=(theme.FONT, 10)).grid(
                row=number, column=1, sticky="ew", padx=(10, 0), pady=2, ipady=3)
        names_frame.columnconfigure(1, weight=1)

    for variable in selected:
        variable.trace_add("write", rebuild)
    rebuild()

    def save() -> None:
        cuts = [candidate["index"] for candidate, variable in zip(candidates, selected) if variable.get()]
        if not cuts:
            messagebox.showinfo("Meeting splits", "Select at least one break.", parent=dialog)
            return
        names = [variable.get().strip() for variable in entries]
        invalid = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
        if any(not name or name.endswith((".", " ")) or invalid.search(name)
               or name.upper().split(".")[0] in {"CON", "PRN", "AUX", "NUL", "COM1", "LPT1"}
               for name in names):
            messagebox.showerror("Invalid file name", "Use names without Windows path characters or trailing dots.", parent=dialog)
            return
        if len({name.casefold() for name in names}) != len(names):
            messagebox.showerror("Duplicate file name", "Give each meeting a different name.", parent=dialog)
            return
        destinations = [transcript.parent / (name + ".txt") for name in names]
        if any(path == transcript or path.exists() for path in destinations):
            messagebox.showerror("File already exists", "A named file already exists. Choose another name.", parent=dialog)
            return
        boundaries = [0, *cuts, len(units)]
        try:
            for path, start, end in zip(destinations, boundaries, boundaries[1:]):
                path.write_text(meeting_split.render(units[start:end],
                                data.get("timestamps", True), data.get("silence_note_ms", 60_000)),
                                encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("Could not save meeting files", str(exc), parent=dialog)
            return
        messagebox.showinfo("Meeting files saved", "Created:\n" + "\n".join(p.name for p in destinations), parent=dialog)
        dialog.destroy()

    buttons = ttk.Frame(footer, style="App.TFrame")
    buttons.pack(fill="x")
    ttk.Button(buttons, text="Save meeting text files", style="Accent.TButton", command=save).pack(side="right")
    ttk.Button(buttons, text="Later", style="Ghost.TButton", command=dialog.destroy).pack(side="right", padx=(0, 8))
    return dialog
