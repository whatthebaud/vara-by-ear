#!/usr/bin/env python3
"""Decoder for VARA HF transmissions in a recording or a live audio stream.

    python3 vara_turbo_decode.py RECORDING.wav
    python3 vara_turbo_decode.py RECORDING.wav --seeds TABLE,WHITENING
    some-audio-source | python3 vara_turbo_decode.py -

Input is upper sideband receiver audio with the signal centered on 1500 Hz:
any audio file libsndfile reads (first channel, any sample rate), or raw
48 kHz 16-bit mono samples on standard input.

What it decodes:

  * data frames at every level of the 500, 2300 and 2750 Hz tables
    (tone-shift, PSK, and OFDM with PSK, 16QAM and 32QAM cells), each verified
    by its checksum, including frames whose start or end is missing;
  * the callsign frame that follows a CQ, and connection headers;
  * control frames in all three formats and tone sets, and, once two
    different frames of a session have been heard, what each one means
    (connect request and reply, start level, the acknowledgements, break,
    go-ahead and so on) for both stations;
  * the Morse identification at the end of a session, and the tuning tone.

It contains no tables, seeds or codewords. The two seeds are worked out from
the audio:

  * table seed: for each of the 65,536 states the generator's seeding routine
    can produce, the hop pattern and pilots of a tone-shift level are
    generated and laid over the audio; only the right one makes the pilot
    tones line up, and ties are settled by decoding;
  * whitening seed: the frames found that way are turbo-decoded and each of
    the 65,536 candidate whitening sequences is tried; only the right one
    makes the checksums pass and leaves the frames' padding empty.

Everything else (whitening sequence, interleavers, hop patterns, pilots, phase
tables, control codebooks) is generated from those. A control frame is
recognized by its shape, the generator state behind its codeword is found by
trying all 2**24 states, and a session's key is found by running that state
back to where the session's codebook began.

What is built in is the protocol's procedure: the generator's arithmetic, the
frame layout of each level, the error-correcting code, the checksum and the
numbering of the control codes. Learning the seeds needs tone-shift frames in
the audio; `--seeds TABLE,WHITENING` (generator states in hex, as printed by
an earlier run) skips that. Text-compressed payloads are expanded with
the phrase list, which `learn_phrases.py` learns from the recording
`lessons.flac` on the first run and keeps in `phrases.bin`.

Requires numpy, scipy, numba and soundfile.
"""
import argparse
import binascii
import struct
from functools import lru_cache
from math import gcd

import numpy as np
import soundfile
from numba import njit, prange
from scipy import signal
from scipy.ndimage import uniform_filter
from scipy.special import logsumexp

# ------------------------------------------------------------------ color

import builtins
import re

COLOR = False             # set from --color; when on, every line printed is colored by what it says


ON_STEP = None             # called as ON_STEP(done, total, what) at each stage of a decode, when set


def _step(done, total, what):
    if ON_STEP is not None:
        ON_STEP(done, total, what)


def _rgb(r, g, b):
    return f"\033[38;2;{r};{g};{b}m"


_RESET, _BOLD = "\033[0m", "\033[1m"
_PINK, _AMBER, _GREEN, _PURPLE, _YELLOW = _rgb(255, 93, 143), _rgb(255, 176, 0), _rgb(61, 220, 151), _rgb(179, 136, 255), _rgb(255, 230, 109)
_RED, _DIM, _FAINT = _rgb(255, 107, 107), _rgb(142, 142, 153), _rgb(74, 74, 84)
_STOPS = ((255, 93, 143), (255, 176, 0), (255, 230, 109), (61, 220, 151), (179, 136, 255))


def _gradient(text):
    """The text with a 24-bit color per character, running through the five signal colors."""
    out, last = [], max(1, len(text) - 1)
    for i, c in enumerate(text):
        at = i / last * (len(_STOPS) - 1)
        k = min(int(at), len(_STOPS) - 2)
        mix = [round(_STOPS[k][j] + (_STOPS[k + 1][j] - _STOPS[k][j]) * (at - k)) for j in range(3)]
        out.append(_rgb(*mix) + c)
    return "".join(out) + _RESET


def banner():
    """The heading shown once at the top of a colored run."""
    return (f"\n  {_BOLD}{_gradient('▪ ▪▪ ▪ ▪▪▪ ▪  vara-by-ear')}{_RESET}  {_DIM}VARA HF, decoded{_RESET}\n"
            f"  {_gradient('━' * 44)}\n")


def _score(match):
    """N/M pilots or tones, with a six-step meter: green when nearly all were received, yellow when most, red below that."""
    got, of = int(match.group(2)), int(match.group(3))
    shade = _GREEN if got >= 0.9 * of else _YELLOW if got >= 0.75 * of else _RED
    lit = max(0, min(6, round(6 * (got / of - 0.5) / 0.5)))
    return f"{match.group(1)}{shade}{got}/{of} {'━' * lit}{_FAINT}{'━' * (6 - lit)}{_RESET}"


def paint(line):
    """One printed line in 24-bit color: the kind of frame, how well it was received, and what it means."""
    out = []
    for part in line.split("\n"):
        if part.startswith("        "):                                   # a frame's detail lines
            label, sep, rest = part.partition(":")
            shade = _RED + _BOLD if "PARTLY" in label else _GREEN if "expanded" in label or "packed text" in label else ""
            out.append(f"{_FAINT}        │ {_DIM}{label.strip()}{sep}{_RESET}{shade}{rest}{_RESET}" if sep else f"{_FAINT}        │ {_DIM}{part.strip()}{_RESET}")
            continue
        if re.match(r"^\d+ data frame\(s\)", part):                       # the closing count
            part = re.sub(r"(\d+) (data frame\(s\))", rf"{_AMBER}{_BOLD}\1{_RESET} \2", part)
            part = re.sub(r"(\d+) (callsign frame\(s\))", rf"{_YELLOW}{_BOLD}\1{_RESET} \2", part)
            part = re.sub(r"(\d+) (control frame\(s\))", rf"{_PINK}{_BOLD}\1{_RESET} \2", part)
            part = re.sub(r"(\d+) (Morse identification\(s\)|tuning tone\(s\))", rf"{_PURPLE}{_BOLD}\1{_RESET} \2", part)
            out.append(f"  {_gradient('━' * 44)}\n  {part}")
            continue
        if part.endswith(":") and not part.startswith(" "):
            out.append(f"{_BOLD}{part}{_RESET}")                          # headings
            continue
        name = re.match(r"^(\S+): ([\d.]+ s)$", part)
        if name:                                                          # the recording and its length
            out.append(f"{_AMBER}{_BOLD}{name.group(1)}{_RESET}{_DIM}: {name.group(2)}{_RESET}")
            continue
        if re.match(r"^  \d+ table seeds give identical", part) or part.startswith("  ["):
            out.append(f"{_DIM}{part}{_RESET}")
            continue
        part = re.sub(r"^(  level \d+ pilots:)", rf"{_PURPLE}\1{_RESET}", part)
        part = re.sub(r"\b(\d[\d,]*) of (\d[\d,]*)\b", lambda m: (_GREEN if m.group(1) == m.group(2) else _AMBER) + _BOLD + m.group(1) + _RESET + _DIM + " of " + m.group(2) + _RESET, part)
        part = re.sub(r"(offset\s+)([-+][\d.]+ Hz)", rf"{_DIM}\1{_RESET}{_PURPLE}\2{_RESET}", part)
        part = re.sub(r"\b(\d+ bytes)\b", rf"{_BOLD}\1{_RESET}", part)
        part = re.sub(r"(valid: |usual rule: |header from |caller |called station )([A-Z0-9]{3,7}(?:-[0-9A-Z]{1,2})?)\b", rf"\1{_YELLOW}{_BOLD}\2{_RESET}", part)
        part = re.sub(r"^(  )(t=\s*[\d.]+ s|\d\d:\d\d:\d\d)", rf"\1{_DIM}\2{_RESET}", part)
        part = re.sub(r"\b(control frame)\b", rf"{_PINK}{_BOLD}◆ \1{_RESET}", part)
        part = re.sub(r"\b(callsign frame)\b", rf"{_YELLOW}{_BOLD}★ \1{_RESET}", part)
        part = re.sub(r"\b(\d+ Hz level \d+)\b", rf"{_AMBER}{_BOLD}■ \1{_RESET}", part)
        part = re.sub(r"\b(Morse identification|tuning tone)\b", rf"{_PURPLE}{_BOLD}♪ \1{_RESET}", part)
        part = re.sub(r"(control frame\S*  )([A-Z][A-Z ,()0-9a-z]*?)(  \()", rf"\1{_BOLD}\2{_RESET}\3", part)
        part = re.sub(r"(  = )(.*)$", lambda m: f"{_FAINT}  → {_RESET}" + (_DIM if "not established" in m.group(2) else _PURPLE) + m.group(2) + _RESET, part)
        part = re.sub(r"(pilots |tones matched |, )(\d+)/(\d+)(?= tones|\b)", _score, part)
        part = re.sub(r"(format \d+, tone set \d+,|codeword drawn from generator state|; control|, calling on| tones\b)", rf"{_DIM}\1{_RESET}", part)
        part = part.replace("checksum valid", f"{_GREEN}✓ checksum valid{_RESET}")
        part = re.sub(r"(its checksum does not follow the usual rule|uncertain|falling behind)", rf"{_YELLOW}\1{_RESET}", part)
        part = re.sub(r"^(  -> )(.*? state )(0x[0-9a-f]{6})", rf"  {_GREEN}✓ \2{_BOLD}\3{_RESET}", part)
        part = re.sub(r"(?<!\033\[1m)\b(0x[0-9a-f]{2,6})\b", rf"{_DIM}\1{_RESET}", part)
        part = re.sub(r"\((sent by|format|the rest|seeding numbers)([^()]*)\)", rf"{_DIM}(\1\2){_RESET}", part)
        out.append(part)
    return "\n".join(out)


# ------------------------------------------------------------------ pictures for the terminal

_HEAT = ((23, 23, 26), (92, 61, 0), (255, 176, 0), (255, 230, 109), (255, 255, 255))
_BLOCKS = " ▁▂▃▄▅▆▇█"


def _bg(r, g, b):
    return f"\033[48;2;{r};{g};{b}m"


def _heat(v):
    """0..1 -> the amber ramp, as (r, g, b)."""
    at = min(max(float(v), 0.0), 1.0) * (len(_HEAT) - 1)
    k = min(int(at), len(_HEAT) - 2)
    return tuple(round(_HEAT[k][j] + (_HEAT[k + 1][j] - _HEAT[k][j]) * (at - k)) for j in range(3))


def _grid(x, lo, hi, cols, bands, window=2048):
    """Signal power in `bands` frequency bands between lo and hi Hz and `cols` time steps, scaled 0..1."""
    if len(x) < 2 * window:
        return np.zeros((bands, cols))
    f, _, s = signal.spectrogram(x, 48000, nperseg=window, noverlap=window // 2, window="hann")
    s = s[(f >= lo) & (f <= hi)]
    rows = np.array_split(np.arange(s.shape[0]), bands)
    columns = np.array_split(np.arange(s.shape[1]), cols) if s.shape[1] >= cols else [np.array([min(i * s.shape[1] // cols, s.shape[1] - 1)]) for i in range(cols)]
    out = np.array([[s[np.ix_(r, c)].max() for c in columns] for r in rows])
    db = 10 * np.log10(out + 1e-20)
    top = np.percentile(db, 99.5)
    return np.clip((db - (top - 28)) / 28, 0, 1)


def waterfall(x, lo, hi, cols, rows):
    """The recording as `rows` lines of text: each character is two frequency bands, one above the other."""
    g = _grid(x, lo, hi, cols, 2 * rows)
    lines = []
    for r in range(rows):
        upper, lower = g[2 * rows - 1 - 2 * r], g[2 * rows - 2 - 2 * r]
        lines.append("".join(_rgb(*_heat(u)) + _bg(*_heat(d)) + "▀" for u, d in zip(upper, lower)) + _RESET)
    return lines


def tone_trace(x, start, span, lo, hi, cols):
    """One frame as a single row: the height of each mark is the frequency of the strongest tone at that moment."""
    seg = x[max(0, int(start * 48000)):int((start + span) * 48000)]
    if len(seg) < 2048:
        return " " * cols
    g = _grid(seg, lo, hi, cols, 8, window=1024)
    out = []
    for c in range(cols):
        k = int(g[:, c].argmax())
        out.append(_rgb(*_heat(0.3 + 0.45 * g[k, c])) + _BLOCKS[k + 1] if g[k, c] > 0.25 else " ")
    return "".join(out) + _RESET


def score_bars(hits, cols, rows=2):
    """Every candidate seed's score, squeezed to `cols` columns of bars: the winners in pink."""
    best = int(hits.max())
    chunks = np.array_split(hits, cols)
    peak = np.array([int(c.max()) for c in chunks])
    floor = int(np.median(hits))                              # what a wrong seed scores: the bars start there
    height = 1 + np.clip((peak - floor) / max(1, 24 - floor), 0, 1) * (rows * 8 - 1)
    lines = []
    for r in range(rows - 1, -1, -1):
        row = []
        for h, p in zip(height, peak):
            fill = int(min(8, max(0, round(h - 8 * r))))
            row.append((_PINK if p == best else _rgb(122, 84, 0)) + _BLOCKS[fill])
        lines.append("".join(row) + _RESET)
    return lines


def timeline(events, duration, cols):
    """Where each decoded frame sits in the recording, on the same scale as the waterfall."""
    cells = [_FAINT + "─"] * cols
    for when, kind, key, text in events:
        shade, mark = {"data": (_AMBER, "■"), "callsign": (_YELLOW, "★"), "control": (_PINK, "◆")}.get(kind, (_PURPLE, "♪"))
        span = key[2] if kind in ("data", "callsign") else 0.0
        if kind == "control":
            span = control_span(text)
        first = min(cols - 1, max(0, int(when / duration * cols)))
        last = min(cols - 1, max(first, int((when + span) / duration * cols) - 1))
        for c in range(first, last + 1):
            cells[c] = shade + ("━" if c > first else mark)
    marks = [" "] * cols
    step = 5 if duration <= 60 else 10 if duration <= 150 else 60
    for second in range(0, int(duration) + 1, step):
        label = f"{second}s"
        at = min(cols - len(label), int(second / duration * cols))
        marks[at:at + len(label)] = label
    return "".join(cells) + _RESET, _DIM + "".join(marks) + _RESET


def panel(title, note=""):
    """The top edge of a panel; its lines are printed with gutter() and it is closed with panel_end()."""
    builtins.print(f"{_FAINT}╭─ {_RESET}{_BOLD}{title}{_RESET}" + (f"  {_DIM}{note}{_RESET}" if note else ""))


def gutter(text=""):
    for line in text.split("\n"):
        builtins.print(f"{_FAINT}│{_RESET} {line}")


def panel_end():
    builtins.print(f"{_FAINT}╰─{_RESET}\n")


def _meter(got, of):
    """'24/24' and a six-step bar, colored by how much was received."""
    part = got / of if of else 0.0
    shade = _GREEN if part >= 0.9 else _YELLOW if part >= 0.75 else _RED
    lit = max(0, min(6, round(6 * (part - 0.5) / 0.5)))
    return f"{shade}{got:>2}/{of:<2} {'━' * lit}{_FAINT}{'━' * (6 - lit)}{_RESET}"


def _row(kind, first):
    """One decoded frame as table cells: (kind label, reception, what it says, small print)."""
    count = re.search(r"(\d+)/(\d+)", first)
    sync = re.search(r"sync ([\d.]+)", first)
    reception = _meter(int(count.group(1)), int(count.group(2))) if count else _meter(round(float(sync.group(1)) * 24), 24) if sync else " " * 12
    state = re.search(r"state (0x[0-9a-f]+)", first)
    if kind == "data":
        level = re.match(r"(\d+) Hz level (\d+)", first)
        size = re.search(r"(\d+) bytes", first)
        tail = re.search(r"control 0x[0-9a-f]{2}(.*)$", first)
        tail = re.sub(r"^[; ]+", "", tail.group(1)) if tail else ""
        header = re.search(r"connection header from (\S+?), offering level (\d+); (.*)$", tail)
        says = f"{_BOLD}{size.group(1)} bytes{_RESET} " + (f"{_GREEN}✓{_RESET}" if "checksum valid" in first else f"{_YELLOW}unverified{_RESET}")
        if header:
            says += f"  connection header from {_YELLOW}{_BOLD}{header.group(1)}{_RESET}"
            tail = f"offers level {header.group(2)} · {header.group(3)}"
        heard = re.search(r"((?:CQ|beacon) from (\S+) in ([A-Za-z0-9]+)(.*)|(\S+) to (\S+)( via \S+)?: (.*)|broadcast: (.*)|first block of a longer broadcast)$", tail)
        if heard:
            tail = tail[:heard.start()].rstrip("; ")
            if heard.group(2):
                says = (f"{_GREEN}✓{_RESET} {_BOLD}{heard.group(1).split()[0]}{_RESET} from {_YELLOW}{_BOLD}{heard.group(2)}{_RESET}"
                        f" in {_PURPLE}{_BOLD}{heard.group(3)}{_RESET}{_DIM}{heard.group(4)}{_RESET}")
            elif heard.group(5):
                says = (f"{_GREEN}✓{_RESET} {_YELLOW}{_BOLD}{heard.group(5)}{_RESET} to {_BOLD}{heard.group(6)}{_RESET}"
                        f"{_DIM}{heard.group(7) or ''}{_RESET}: {_GREEN}{heard.group(8)}{_RESET}")
            else:
                says = f"{_GREEN}✓{_RESET} " + (f"{_GREEN}{heard.group(9)}{_RESET}" if heard.group(9) else f"{_DIM}{heard.group(1)}{_RESET}")
        return f"{_AMBER}{_BOLD}■ {level.group(1)} Hz L{level.group(2)}{_RESET}", reception, says, tail.replace("; ", " · ")
    if kind == "callsign":
        who = first.split(": ", 1)[1] if ": " in first else ""
        call, _, where = who.partition(", ")
        mark = f"{_GREEN}✓{_RESET}" if "checksum valid" in first else f"{_YELLOW}unverified{_RESET}"
        return f"{_YELLOW}{_BOLD}★ callsign{_RESET}", reception, f"{_YELLOW}{_BOLD}{call}{_RESET} {mark}", where
    if kind == "control":
        body = first.split("control frame  ", 1)[-1]
        if "  = " in body:                                              # no session known: only what it seems to announce
            meaning = body.split("  = ", 1)[1]
            says = f"{_DIM}{meaning}{_RESET}" if "not established" in meaning else f"{_PURPLE}{meaning}{_RESET}"
            return f"{_PINK}{_BOLD}◆ control{_RESET}", reception, says, f"state {state.group(1)}" if state and RAW else ""
        name, _, inside = body.partition("  (")
        inside = inside.rstrip(")")
        side = re.search(r"sent by the (\w+)", inside)
        notes = [side.group(1)] if side else []
        notes += re.findall(r"(session key 0x[0-9a-f]+|called station \S+|caller \S+)", inside)
        return f"{_PINK}{_BOLD}◆ control{_RESET}", reception, f"{_BOLD}{name}{_RESET}", " · ".join(notes)
    return f"{_PURPLE}{_BOLD}♪ {'Morse ID' if kind == 'morse' else 'tone'}{_RESET}", " " * 12, first.split(": ", 1)[-1], ""


def _pad(text, width):
    """Pads colored text to a visible width."""
    return text + " " * max(0, width - len(re.sub(r"\033\[[0-9;]*m", "", text)))


def show(a, x, name):
    """The whole of a recording's decode as pictures and a table, for a color terminal."""
    import shutil
    import sys
    width = min(140, max(72, shutil.get_terminal_size((104, 24)).columns))
    cols = width - 12
    duration = max(len(x) / 48000.0, 1e-3)               # an empty recording still gets its (empty) panels

    def working(what="", done=None, total=None):
        """A line that says what is being done, with a bar when the stage is known; replaced by the next one."""
        if not what:
            builtins.print("\r\033[K", end="", flush=True)
            return
        bar = ""
        if total:
            cells = 28
            lit = min(cells, int(cells * done / total))
            bar = _gradient("━" * lit) + _FAINT + "━" * (cells - lit) + _RESET + f" {_BOLD}{min(99, 100 * done // total):3d}%{_RESET}  " if lit else _FAINT + "━" * cells + _RESET + f" {_BOLD}  0%{_RESET}  "
        room = max(10, width - 52)
        builtins.print(f"\r\033[K  {_AMBER}●{_RESET} {bar}{_DIM}{what[:room]}{_RESET}", end="", flush=True)

    global ON_STEP
    ON_STEP = lambda done, total, what: working(what, done, total)

    said, kept = [], {}
    if a.seeds:
        table_state, white_state = (int(v, 16) for v in a.seeds.split(","))
    else:
        working("finding the seeds: laying 65,536 candidates over the audio")
        learned = learn_seeds(x, said.append, kept)
        if learned is None:
            working()
            for line in said:
                builtins.print(f"  {_DIM}{line.strip()}{_RESET}")
            raise SystemExit("the seeds could not be learned: this recording has no two readable tone-shift frames of one level")
        table_state, white_state = learned
    working("decoding")
    events = decode_all(x, a, table_state, white_state)
    ON_STEP = None
    working()

    # The picture is drawn as wide as what was found: 500 Hz transmissions get a closer view.
    wide = any((kind == "data" and key[0] != 500) or (kind == "control" and re.search(r"tone set [23]|\b(2300|2750) Hz", text))
               for _, kind, key, text in events)
    lo, hi = (250, 2950) if wide else (1150, 1850)

    panel(name, f"{duration:.1f} s")
    for i, line in enumerate(waterfall(x, lo, hi, cols, 6)):
        gutter(line + (f" {_DIM}{hi} Hz{_RESET}" if i == 0 else f" {_DIM}{lo} Hz{_RESET}" if i == 5 else ""))
    line, marks = timeline(events, duration, cols)
    gutter(line)
    gutter(marks)
    gutter()

    if a.seeds:
        gutter(f"{_BOLD}SEEDS{_RESET}  {_DIM}given on the command line{_RESET}")
    else:
        gutter(f"{_BOLD}SEEDS{_RESET}  {_DIM}each of the 65,536 candidate table seeds, by how many pilot tones it lines up{_RESET}")
        hits = kept["hits"]
        best = int(hits.max())
        rest = int(hits[hits < best].max()) if (hits < best).any() else 0
        for line in score_bars(hits, cols):
            gutter(line)
        gutter(f"{_PINK}{_BOLD}{int((hits == best).sum())}{_RESET} of 65,536 reach {_GREEN}{_BOLD}{best}/24{_RESET}"
               f"   {_DIM}next best {rest}/24 · found on level {kept['level']} frames{_RESET}")
        gutter(f"{_GREEN}✓{_RESET} table seed {_BOLD}0x{table_state:06x}{_RESET}   {_GREEN}✓{_RESET} whitening seed {_BOLD}0x{white_state:06x}{_RESET}"
               f"   {_DIM}settled by decoding the frames{_RESET}")
    gutter()

    counts = {k: sum(1 for e in events if e[1] == k) for k in ("data", "callsign", "control", "morse", "tuning")}
    tally = "   ".join(f"{shade}{_BOLD}{counts[k]}{_RESET} {label}" for k, shade, label in
                       (("data", _AMBER, "data"), ("callsign", _YELLOW, "callsign"), ("control", _PINK, "control"),
                        ("morse", _PURPLE, "Morse ID"), ("tuning", _PURPLE, "tuning tone")) if counts[k])
    gutter(f"{_BOLD}FRAMES{_RESET}  {tally or _DIM + 'none found' + _RESET}")
    gutter(f"{_DIM}{'time':>9}  {'tones':<24}  {'kind':<14}  {'received':<12}  contents{_RESET}")
    for when, kind, key, text in events:
        first, _, rest = text.partition("\n")
        span = key[2] if kind in ("data", "callsign") else control_span(first) if kind == "control" else 0.0
        trace = tone_trace(x, when, span, lo, hi, 24) if span else " " * 24
        notes = re.findall(r"  \[([^\]]+)\]", first)                   # how it was received: joined late, cut short, which receiver
        label, reception, says, small = _row(kind, re.sub(r"  \[[^\]]+\]", "", first))
        small = " · ".join([small] * bool(small) + notes)
        # What the frame carried, in the most readable form there is: expanded text, then
        # packed text, then the bytes as text. It goes in the row; the rest is for --raw.
        details = [d.strip() for d in rest.split("\n")] if rest else []
        carried = next((d.partition(": ")[2] for want in ("expanded to", "as text")
                        for d in details if d.startswith(want)), "")
        partly = any("PARTLY" in d for d in details)
        room = max(20, width - 78)
        if re.search(r"; ((CQ|beacon) from |\S+ to \S+|broadcast: |first block of a longer broadcast)", first):
            carried = ""                                                  # the row already says what the broadcast is
        if carried.strip():
            shade = _RED if partly else _GREEN
            says += f"  {shade}{carried.strip()[:room]}{_RESET}" + (f"{_DIM}…{_RESET}" if len(carried.strip()) > room else "")
        gutter(f"{_DIM}{when:7.2f} s{_RESET}  {trace}  {_pad(label, 14)}  {_pad(reception, 12)}  {says}" + (f"  {_DIM}{small}{_RESET}" if small else ""))
        if len(carried.strip()) > room:                                   # the whole of it, under the row
            import textwrap
            for piece in textwrap.wrap(carried.strip(), max(30, width - 62)):
                gutter(" " * 55 + f"{_GREEN}{piece}{_RESET}")
        # Under the row: the payload's bytes, and with --raw everything else there is.
        for detail in details:
            if RAW or detail.startswith("payload"):
                name_, sep, value = detail.partition(":")
                shown = value if RAW or len(value) <= width - 62 - len(name_) else value[:max(8, width - 64 - len(name_))] + "…"
                gutter(" " * 55 + (f"{_DIM}{name_}{sep}{shown}{_RESET}" if sep else f"{_DIM}{detail}{_RESET}"))
    for run in transmissions(events)[0] if a.show else []:
        said = conversation(run, max(60, width - 16))
        if said:
            gutter()
            gutter(f"{_BOLD}MESSAGES{_RESET}  {_DIM}transmission at {run['start']:.1f} s"
                   + (f" · connection opened by {_RESET}{_YELLOW}{_BOLD}{run['caller']}{_RESET}{_DIM}" if run["caller"] else "")
                   + f" · {len(run['data'])} bytes in {run['frames']} data frame(s){_RESET}")
            for kind, line in said:
                gutter(f"  {_PURPLE}{line}{_RESET}" if kind == "note" else f"  {_GREEN}{line}{_RESET}")
    saved = save_transmissions(events, a.save, name) if a.save else []
    if saved:
        gutter()
        gutter(f"{_BOLD}SAVED{_RESET}")
        for path, what in saved:
            gutter(f"{_GREEN}✓{_RESET} {path}  {_DIM}{what}{_RESET}")
    panel_end()


def print(*args, **kwargs):
    """The built-in print, with color when it is switched on."""
    if COLOR and len(args) == 1 and isinstance(args[0], str):
        args = (paint(args[0]),)
    builtins.print(*args, **kwargs)

# ------------------------------------------------------------------ generator

class Rnd:
    """The protocol's generator: a 24-bit linear congruential generator with
    single-precision output, seeded the way the original runtime does it."""

    def __init__(self):
        self.state = 0x050000

    def seeded(self, n):
        self.state = 0x395886                                   # reset value
        hi = struct.unpack("<Q", struct.pack("<d", float(n)))[0] >> 32
        mix = ((hi & 0xFFFF) ^ (hi >> 16)) & 0xFFFF
        self.state = (self.state & 0xFF) | (mix << 8)
        return self

    def at(self, state):
        self.state = state
        return self

    def reseed(self, x):
        """The per-use reseed: reset, seed with x mod 32768, then step x // 32768 + 1 times."""
        self.seeded(x % 32768)
        for _ in range(x // 32768 + 1):
            self.state = (self.state * 0xFD43FD + 0xC39EC3) & 0xFFFFFF
        return self

    def draw(self, m):
        """floor(float32(state / 2**24) * m), the product rounded to single precision."""
        self.state = (self.state * 0xFD43FD + 0xC39EC3) & 0xFFFFFF
        product = self.state * m
        shift = max(0, product.bit_length() - 24)
        rounded = product >> shift
        if shift:
            rest, half = product & ((1 << shift) - 1), 1 << (shift - 1)
            if rest > half or (rest == half and rounded & 1):
                rounded += 1
        return (rounded << shift) >> 24

    def permutation(self, n):
        out, seen = [], bytearray(n)
        while len(out) < n:
            v = self.draw(n)
            if not seen[v]:
                seen[v] = 1
                out.append(v)
        return out


RESET_LOW_BYTE = 0x86      # every seeded state keeps the low byte of the generator's reset value
GRAY = [0, 1, 3, 2, 7, 6, 4, 5, 15, 14, 12, 13, 8, 9, 11, 10]
PUNCTURE = {2: 1, 3: 2, 4: 4, 6: 8, 7: 10}
RATE = {2: (1, 3), 3: (1, 2), 4: (2, 3), 6: (4, 5), 7: (5, 6)}

# The level tables, rows 1 to 17 of each bandwidth (section 7). Every row is
# listed because the tables of a level are drawn after those of all earlier rows.
#   FSK:  ("fsk", symbols, samples per symbol at 3 kHz, first bin, last bin, tone step, bits per symbol, rate index)
#   PSK:  ("psk", symbols, carriers, markers, bits per symbol, rate index, carrier frequencies, pulse span)
#   OFDM: ("ofdm", symbols, carriers, markers, bits per symbol, rate index, QAM pilots, coded bits, first bin)
def _ofdm(symbols, carriers, markers, bps, rate, qam, coded, first):
    return ("ofdm", symbols, carriers, markers, bps, rate, qam, coded, first)


ROWS = {
    500: [
        ("fsk", 125, 128, 54, 74, 2, 3, 2), ("fsk", 229, 64, 27, 37, 1, 3, 2), ("fsk", 227, 64, 27, 37, 1, 3, 3),
        ("psk", 394, 2, 18, 1, 3, [1350, 1650], 0.5), ("psk", 395, 2, 18, 2, 3, [1350, 1650], 0.5),
        ("psk", 376, 3, 12, 2, 3, [1320, 1500, 1680], 2),
        _ofdm(150, 11, 4, 2, 3, False, 3168, 27), _ofdm(150, 11, 4, 2, 4, False, 3168, 27), _ofdm(150, 11, 4, 2, 6, False, 3168, 27),
        _ofdm(150, 11, 4, 3, 4, False, 4752, 27), _ofdm(150, 11, 4, 3, 6, False, 4752, 27),
        _ofdm(155, 11, 4, 4, 7, True, 5720, 27), _ofdm(155, 11, 4, 5, 6, True, 7150, 27),
        ("psk", 451, 2, 18, 2, 3, [1350, 1650], 0.5), ("fsk", 93, 128, 54, 74, 2, 3, 2),
        _ofdm(51, 11, 4, 5, 6, True, 2145, 27), _ofdm(51, 11, 4, 5, 6, True, 2145, 27),
    ],
    2300: [
        ("fsk", 125, 128, 33, 96, 2, 3, 2), ("fsk", 229, 64, 17, 48, 2, 3, 2), ("fsk", 229, 64, 17, 48, 2, 4, 3),
        ("fsk", 396, 32, 9, 24, 1, 4, 3),
        ("psk", 376, 3, 12, 2, 3, [900, 1500, 2100], 0.5), ("psk", 365, 4, 9, 2, 3, [750, 1250, 1750, 2250], 0.5),
        ("psk", 355, 6, 6, 2, 3, [700, 1020, 1340, 1660, 1980, 2300], 2),
        ("psk", 352, 8, 5, 2, 3, [702, 930, 1158, 1386, 1614, 1842, 2070, 2298], 2),
        ("psk", 349, 10, 4, 2, 3, [555, 765, 975, 1185, 1395, 1605, 1815, 2025, 2235, 2445], 1),
        _ofdm(150, 49, 1, 2, 3, False, 14406, 8), _ofdm(150, 49, 1, 2, 4, False, 14406, 8), _ofdm(150, 49, 1, 2, 6, False, 14406, 8),
        _ofdm(150, 49, 1, 3, 4, False, 21609, 8), _ofdm(150, 49, 1, 3, 6, False, 21609, 8),
        _ofdm(155, 49, 1, 4, 7, True, 26068, 8), _ofdm(155, 49, 1, 5, 6, True, 32585, 8),
        _ofdm(51, 11, 4, 5, 6, True, 2145, 27),
    ],
    2750: [
        ("fsk", 125, 128, 24, 103, 2, 3, 2), ("fsk", 229, 64, 12, 51, 2, 3, 2), ("fsk", 229, 64, 12, 51, 2, 4, 3),
        ("fsk", 396, 32, 6, 25, 1, 4, 3),
        ("psk", 376, 3, 12, 2, 3, [600, 1500, 2400], 0.5), ("psk", 365, 4, 9, 2, 3, [510, 1170, 1830, 2490], 0.5),
        ("psk", 355, 6, 6, 2, 3, [450, 870, 1290, 1710, 2130, 2550], 2),
        ("psk", 352, 8, 5, 2, 3, [380, 700, 1020, 1340, 1660, 1980, 2300, 2620], 2),
        ("psk", 349, 10, 4, 2, 3, [375, 625, 875, 1125, 1375, 1625, 1875, 2125, 2375, 2625], 1),
        ("psk", 349, 13, 3, 2, 3, [240, 450, 660, 870, 1080, 1290, 1500, 1710, 1920, 2130, 2340, 2550, 2760], 1),
        _ofdm(150, 59, 1, 2, 3, False, 17346, 3), _ofdm(150, 59, 1, 2, 4, False, 17346, 3), _ofdm(150, 59, 1, 2, 6, False, 17346, 3),
        _ofdm(150, 59, 1, 3, 4, False, 26019, 3), _ofdm(150, 59, 1, 3, 6, False, 26019, 3),
        _ofdm(155, 59, 1, 4, 7, True, 31388, 3), _ofdm(155, 59, 1, 5, 6, True, 39235, 3),
    ],
}
ROWS_500 = ROWS[500]
LADDER = {500: 13, 2300: 16, 2750: 17}


def rate_index(row):
    return row[7] if row[0] == "fsk" else row[5]


def coded_bits(row):
    if row[0] == "fsk":
        return (row[1] - 1 - 24) * row[6]
    if row[0] == "psk":
        return row[2] * (row[1] - 2 - row[3]) * row[4]
    return row[7]


def info_bits(row):
    num, den = RATE[rate_index(row)]
    return (coded_bits(row) - 12) // den * num


class Level:
    """Everything a receiver needs for one level, generated, not loaded."""

    def __init__(self, number, row, channel, turbo, other):
        self.number, self.row = number, row
        self.n, self.k = coded_bits(row), info_bits(row)
        self.channel, self.turbo = np.array(channel), np.array(turbo)
        self.frame_bytes = self.k // 8
        self.kind, self.symbols = row[0], row[1]
        self.rate = rate_index(row)
        self.period = PUNCTURE[self.rate]
        if row[0] == "fsk":
            _, _, self.sps, self.first, self.last, self.step, self.bps, _ = row
            self.hops, self.pilot_at, self.pilot_value = other
        else:
            self.carriers, self.nmarkers, self.bps = row[2], row[3], row[4]
            self.markers = other                       # per carrier, the symbol positions that carry no data
            if row[0] == "psk":
                self.freqs, self.span = row[6], row[7]
            else:
                self.qam, self.first = row[6], row[8]


def fsk_other(rnd, row):
    _, symbols, _, first, last, step, bps, _ = row
    bins = last - first + 1
    choices = bins // step + 1 if step > 1 else bins
    hops = [first + (1 if step > 1 and i % 2 == 0 else 0) + step * rnd.draw(choices) for i in range(symbols - 1)]
    inc, acc, rows = np.float32((symbols - 2) / 24), np.float32(1.0), []
    for _ in range(24):
        acc = np.float32(acc + inc)
        rows.append(int(acc))
    values = [(2 ** bps // 8) * rnd.draw(8) for _ in rows]
    return hops, [r - 2 for r in rows], values


def marker_other(rnd, row):
    """Marker positions of a PSK or OFDM level; drawn only to keep the stream in step."""
    symbols, carriers, markers = row[1], row[2], row[3]
    qam = row[0] == "ofdm" and row[6]
    first = row[8] if row[0] == "ofdm" else 0
    out = []
    for c in range(carriers):
        seen = []
        while len(seen) < markers:
            v = 3 + (first + c) % 2 + 8 * rnd.draw((symbols - 3) // 8) if qam else 5 + rnd.draw(symbols - 8)
            if v not in seen:
                seen.append(v)
        out.append(seen)
    return out


@lru_cache(maxsize=16)
def build_levels(upto, table_state, bandwidth=500):
    """Levels 1..upto of one bandwidth. Each bandwidth draws its own tables from the same seed."""
    rnd = Rnd().at(table_state)
    levels = {}
    for number, row in enumerate(ROWS[bandwidth][:upto], 1):
        channel = rnd.permutation(coded_bits(row))
        turbo = rnd.permutation(info_bits(row))
        other = fsk_other(rnd, row) if row[0] == "fsk" else marker_other(rnd, row)
        levels[number] = Level(number, row, channel, turbo, other)
    return levels


@lru_cache(maxsize=16)
def whitening(count, state):
    rnd = Rnd().at(state)
    return np.array([rnd.draw(2) for _ in range(count)], np.uint8)


def seeding_numbers(state, limit=1 << 16):
    """Whole numbers whose seeding gives this state (several do)."""
    return [n for n in range(limit) if Rnd().seeded(n).state == state]


def crc16(data):
    """CRC-16/GENIBUS: the CCITT polynomial from 0xFFFF, result inverted."""
    return binascii.crc_hqx(bytes(data), 0xFFFF) ^ 0xFFFF

# ------------------------------------------------------------------ turbo decoder

def _trellis():
    nxt = np.zeros((8, 2), np.int64)
    par = np.zeros((8, 2), np.int64)
    for s in range(8):
        r0, r1, r2 = s & 1, (s >> 1) & 1, (s >> 2) & 1
        for u in (0, 1):
            fb = u ^ r0 ^ r1
            par[s, u] = fb ^ r2 ^ r0
            nxt[s, u] = r1 | (r2 << 1) | (fb << 2)
    return nxt, par


NEXT, PARITY = _trellis()
NEG = -1.0e30


@njit(cache=True)
def _siso(sys_llr, par_llr, prior, nxt, par):
    steps = len(sys_llr)
    alpha = np.full((steps + 1, 8), NEG)
    alpha[0, 0] = 0.0
    for t in range(steps):
        one = sys_llr[t] + prior[t]
        for s in range(8):
            a = alpha[t, s]
            if a <= NEG:
                continue
            for u in range(2):
                value = a + u * one + par[s, u] * par_llr[t]
                n = nxt[s, u]
                if value > alpha[t + 1, n]:
                    alpha[t + 1, n] = value
    beta = np.full(8, NEG)
    beta[0] = 0.0
    out = np.zeros(steps)
    out_parity = np.zeros(steps)
    for t in range(steps - 1, -1, -1):
        one = sys_llr[t] + prior[t]
        new = np.full(8, NEG)
        best = np.full(2, NEG)
        best_parity = np.full(2, NEG)
        for s in range(8):
            for u in range(2):
                through = u * one + par[s, u] * par_llr[t] + beta[nxt[s, u]]
                if through > new[s]:
                    new[s] = through
                total = alpha[t, s] + through
                if total > best[u]:
                    best[u] = total
                if total > best_parity[par[s, u]]:
                    best_parity[par[s, u]] = total
        beta = new
        out[t] = best[1] - best[0]
        out_parity[t] = best_parity[1] - best_parity[0]
    return out, out_parity


def siso(sys_llr, par_llr, prior, parity=False):
    """Max-log BCJR for one terminated 8-state constituent code. All inputs have
    one value per trellis step (data steps then three tail steps). Returns the
    full value of each step's input bit, and with parity=True also of its parity bit."""
    out, out_parity = _siso(np.asarray(sys_llr, np.float64), np.asarray(par_llr, np.float64), np.asarray(prior, np.float64), NEXT, PARITY)
    return (out, out_parity) if parity else out


def turbo_decode(coded_llr, level, iterations=8, feedback=False):
    """coded_llr: one value per coded bit in encoder order (after undoing the
    channel interleaver), positive meaning 1. Returns the K information bits.
    With feedback=True also returns, per coded bit, what the decoder has come
    to believe beyond what it was given (zero where it has no view)."""
    k, p = level.k, level.period
    sys_, par1, par2 = np.zeros(k + 3), np.zeros(k + 3), np.zeros(k + 3)
    sys2_tail = np.zeros(3)
    where_sys, where_p1, where_p2 = np.full(k + 3, -1), np.full(k + 3, -1), np.full(k + 3, -1)
    at = 0
    for t in range(k):
        sys_[t] = coded_llr[at]; where_sys[t] = at; at += 1
        if p == 1 or t % p == 0:
            par1[t] = coded_llr[at]; where_p1[t] = at; at += 1
        if p == 1 or t % p == p // 2:
            par2[t] = coded_llr[at]; where_p2[t] = at; at += 1
    for j in range(3):
        sys_[k + j], par1[k + j], sys2_tail[j], par2[k + j] = coded_llr[at:at + 4]
        where_sys[k + j], where_p1[k + j], where_p2[k + j] = at, at + 1, at + 3
        at += 4
    perm = level.turbo
    sys2 = np.concatenate([sys_[:k][perm], sys2_tail])
    extrinsic = np.zeros(k)
    full = np.zeros(k)
    for _ in range(iterations):
        prior = np.concatenate([extrinsic, np.zeros(3)])
        full1 = siso(sys_, par1, prior)
        handed = 0.75 * (full1[:k] - sys_[:k] - extrinsic)
        prior2 = np.concatenate([handed[perm], np.zeros(3)])
        full2 = siso(sys2, par2, prior2)
        back = 0.75 * (full2[:k] - sys2[:k] - prior2[:k])
        extrinsic = np.zeros(k); extrinsic[perm] = back
        full = np.zeros(k); full[perm] = full2[:k]
    bits = (full > 0).astype(np.uint8)
    if not feedback:
        return bits
    prior = np.concatenate([extrinsic, np.zeros(3)])
    _, post1 = siso(sys_, par1, prior, parity=True)
    handed = 0.75 * (siso(sys_, par1, prior)[:k] - sys_[:k] - extrinsic)
    _, post2 = siso(sys2, par2, np.concatenate([handed[perm], np.zeros(3)]), parity=True)
    belief = np.zeros(len(coded_llr))
    belief[where_sys[:k]] = full - sys_[:k]
    ok = where_p1 >= 0
    belief[where_p1[ok]] = (post1 - par1)[ok]
    ok = where_p2 >= 0
    belief[where_p2[ok]] = (post2 - par2)[ok]
    return bits, belief

def turbo_encode(info, level):
    """The transmit side of the code: K information bits -> the N on-air bits.
    Used to check how well a decoded frame explains what was received."""
    perm = level.turbo

    def constituent(inputs):
        r0 = r1 = r2 = 0
        systematic, parity = [], []
        for u in list(inputs) + [None] * 3:
            if u is None:
                u = r0 ^ r1                                  # tail: drive the encoder back to zero
            fb = u ^ r0 ^ r1
            systematic.append(u); parity.append(fb ^ r2 ^ r0)
            r0, r1, r2 = r1, r2, fb
        return systematic, parity

    info = [int(b) for b in info]
    s1, p1 = constituent(info)
    s2, p2 = constituent([info[i] for i in perm])
    out, p = [], level.period
    for t in range(level.k):
        out.append(s1[t])
        if p == 1 or t % p == 0:
            out.append(p1[t])
        if p == 1 or t % p == p // 2:
            out.append(p2[t])
    for j in range(3):
        out += [s1[level.k + j], p1[level.k + j], s2[level.k + j], p2[level.k + j]]
    coded = np.array(out + [0] * (level.n - len(out)), np.uint8)
    return coded[level.channel]


# ------------------------------------------------------------------ audio

def to_48k(x, rate):
    """Audio at any sample rate -> 48 kHz, float32. Rates with no small ratio to 48 kHz
    (a receiver whose clock gives 12001 Hz, say) are brought close with a whole-number
    step and then interpolated the rest of the way."""
    rate = int(rate)
    if rate == 48000 or len(x) == 0:
        return np.asarray(x, np.float32)
    g = gcd(48000, rate)
    if 48000 // g <= 320:
        return signal.resample_poly(x, 48000 // g, rate // g).astype(np.float32)
    from scipy import interpolate
    step = max(1, int(round(48000 / rate)))
    y = signal.resample_poly(x, step, 1) if step > 1 else np.asarray(x)
    at = np.arange(int(round(len(x) * 48000.0 / rate))) / 48000.0
    return interpolate.CubicSpline(np.arange(len(y)) / float(rate * step), y, extrapolate=True)(at).astype(np.float32)


def read_wav(path):
    """Any audio file libsndfile reads -> first channel at 48 kHz, float32."""
    x, rate = soundfile.read(path, dtype="float32", always_2d=True)
    return to_48k(x[:, 0], rate)


OVERSAMPLE = 4          # frequency points per tone spacing
STEPS = 8               # time points per symbol


_TONES = {}                 # tone spectra already computed for the audio being decoded, by symbol length


def tone_power(x, level):
    """Power at every (eighth of a symbol, quarter of a tone spacing) around the level's tones.
    Levels with the same symbol length share one computation: it is made once, over the
    whole audio band, and each level takes its own slice."""
    length = 16 * level.sps
    hop, size = length // STEPS, length * OVERSAMPLE
    spacing = OVERSAMPLE                                  # frequency points per tone bin
    lo, hi = (level.first - 4) * spacing, (level.last + 5) * spacing
    wide_lo, wide_hi = int(150 * level.sps / 3000) * spacing, int(3100 * level.sps / 3000 + 1) * spacing
    key = (id(x), len(x), level.sps)
    if key not in _TONES or lo < wide_lo or hi > wide_hi:
        if lo < wide_lo or hi > wide_hi:
            wide_lo, wide_hi = min(lo, wide_lo), max(hi, wide_hi)
        count = max(0, (len(x) - length) // hop)        # audio shorter than one analysis window gives no rows
        out = np.zeros((count, wide_hi - wide_lo), np.float32)
        index = np.arange(length)
        for start in range(0, count, 2048):
            stop = min(count, start + 2048)
            frames = x[(np.arange(start, stop) * hop)[:, None] + index[None, :]]
            out[start:stop] = np.abs(np.fft.rfft(frames, size, axis=1)[:, wide_lo:wide_hi]) ** 2
        _TONES[key] = (out, wide_lo, x)                   # the audio is kept with it, so its identity cannot be reused
    out, wide_lo, _ = _TONES[key]
    return out[:, lo - wide_lo:hi - wide_lo], lo


def tone_bins(level):
    """(symbols - 1, 2**bps) tone bin of every symbol for every possible value."""
    nbins = level.last - level.first + 1
    hops = np.array(level.hops)[:, None]
    t = np.arange(2 ** level.bps)[None, :]
    return level.first + (hops + level.step * t - level.first) % nbins


def find_and_decode(x, level, white, accept_clean=False):
    power, lo = tone_power(x, level)
    bins = tone_bins(level)                               # (S, 8)
    symbols = level.symbols - 1
    pilots = np.array(level.pilot_at)
    values = np.array(level.pilot_value)
    last_start = power.shape[0] - STEPS * symbols
    if last_start <= 0:
        return []
    starts = np.arange(last_start)
    span = int(round(60.0 / (3000.0 / level.sps) * OVERSAMPLE))      # search +-60 Hz
    best_hits = np.zeros(last_start, np.int16)
    best_energy = np.zeros(last_start, np.float32)
    best_offset = np.zeros(last_start, np.int16)
    for offset in range(-span, span + 1):
        cols = bins[pilots] * OVERSAMPLE - lo + offset                # (24, 8)
        hits = np.zeros(last_start, np.int16)
        energy = np.zeros(last_start, np.float32)
        for p in range(len(pilots)):
            e = power[starts + STEPS * pilots[p]][:, cols[p]]         # (starts, 8)
            hit = e.argmax(1) == values[p]
            hits += hit
            energy += e[:, values[p]] / (e.sum(1) + 1e-20)
        better = (hits > best_hits) | ((hits == best_hits) & (energy > best_energy))
        best_hits[better], best_energy[better], best_offset[better] = hits[better], energy[better], offset
    frames, taken = [], []
    score = best_hits.astype(np.float32) + best_energy / 24.0
    for start in np.argsort(-score):
        if best_hits[start] < 14:
            break
        if any(abs(int(start) - t) < STEPS * symbols // 2 for t in taken):
            continue
        frame = decode_at(power, lo, bins, level, white, int(start), int(best_offset[start]), accept_clean=accept_clean)
        if frame is not None:
            taken.append(int(start))
            hop = 16 * level.sps // STEPS
            frames.append((start * hop / 48000.0, int(best_offset[start]) * (3000.0 / level.sps) / OVERSAMPLE, int(best_hits[start]), frame))
    return sorted(frames)


def decode_at(power, lo, bins, level, white, start, offset, raw=False, accept_clean=False):
    """Decodes the frame at one position. With raw=True the checksum is not
    tested (the whitening is not known yet) and the decoded bits are returned
    for both possible bit orders."""
    symbols = level.symbols - 1
    cols = bins * OVERSAMPLE - lo + offset                            # (S, 8)
    rows = start + STEPS * np.arange(symbols)
    energy = power[rows[:, None], cols]                               # (S, 8)
    # A steady carrier or birdie sits in one tone bin for the whole frame and
    # would win every symbol whose candidate tones include it. The frame's own
    # tones hop, so the median of each bin over the frame is what is always
    # there: take it away before comparing tones.
    floor = np.median(power[rows], axis=0)
    energy = np.clip(energy - floor[cols], 0.0, None)
    data = np.ones(symbols, bool); data[level.pilot_at] = False
    energy = np.sqrt(energy[data])
    energy = energy / (np.median(energy) + 1e-20)
    labels = np.array(GRAY[:2 ** level.bps])                          # value sent for each bit pattern
    for msb_first in (True, False):
        soft = np.zeros((energy.shape[0], level.bps))
        for b in range(level.bps):
            shift = level.bps - 1 - b if msb_first else b
            one = ((np.arange(2 ** level.bps) >> shift) & 1) == 1
            soft[:, b] = energy[:, labels[one]].max(1) - energy[:, labels[~one]].max(1)
        received = soft.reshape(-1)[:level.n]
        coded = np.zeros(level.n)
        coded[level.channel] = received                               # on-air bit i is coded bit channel[i]
        bits = turbo_decode(coded, level)
        usable = level.frame_bytes * 8
        if raw:
            if msb_first:
                candidates = []
            candidates.append(bits[:usable].copy())
            if not msb_first:
                return candidates
            continue
        plain = bits[:usable] ^ white[:usable]
        frame = np.packbits(plain).tobytes()
        if crc16(frame[:-2]) == int.from_bytes(frame[-2:], "big"):
            return frame
        if accept_clean and msb_first:
            # Some stations send frames whose checksum does not follow the usual
            # rule. If re-encoding what was decoded reproduces every on-air bit,
            # the frame was received exactly as sent and is reported, marked.
            info = np.zeros(level.k, np.uint8); info[:len(bits)] = bits
            if not (turbo_encode(info, level) != (received > 0)).any():
                return b"UNVERIFIED" + frame
    return None

# ------------------------------------------------------------------ learning the seeds from the recording

def strongest_tone(x, row):
    """For every eighth of a symbol: which quarter-bin holds the strongest tone,
    and whether one tone clearly dominates there."""
    probe = Level.__new__(Level)
    _, probe.symbols, probe.sps, probe.first, probe.last, probe.step, probe.bps, probe.rate = row
    power, lo = tone_power(x, probe)
    top = power.argmax(1)
    clear = power.max(1) > 8.0 * np.median(power, axis=1)   # a tone standing out of the noise
    return (top + lo).astype(np.int32), clear


@njit(cache=True)
def _draw(state, m):
    """Rnd.draw, compiled: (new state, floor(float32(state / 2**24) * m))."""
    state = (state * 0xFD43FD + 0xC39EC3) & 0xFFFFFF
    product = state * m
    shift = 0
    while (product >> shift) >= 16777216:
        shift += 1
    rounded = product >> shift
    if shift > 0:
        rest = product & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rest > half or (rest == half and (rounded & 1) == 1):
            rounded += 1
    return state, (rounded << shift) >> 24


@njit(cache=True)
def _skip_permutation(state, n, seen):
    """Advances the generator past one interleaver (drawn by rejection)."""
    seen[:n] = 0
    count = 0
    while count < n:
        state, v = _draw(state, n)
        if seen[v] == 0:
            seen[v] = 1
            count += 1
    return state


@njit(cache=True, parallel=True)
def _score_table_states(sizes, fsk, pilot_at, observed, low_byte, oversample):
    """For every seedable generator state: how many of the 24 pilots of the last
    listed level line up, at the best of the candidate frame positions.
    sizes: per level, coded and information bits. fsk: per level, symbols, first
    bin, last bin, tone step, bits per symbol. observed: (24, positions), the
    quarter-bin of the clear tone at each pilot of each position, or -1."""
    out = np.zeros(65536, np.int32)
    levels = sizes.shape[0]
    positions = observed.shape[1]
    for mix in prange(65536):
        state = low_byte | (mix << 8)
        seen = np.zeros(8192, np.uint8)
        hops = np.zeros(512, np.int64)
        values = np.zeros(24, np.int64)
        for r in range(levels):
            state = _skip_permutation(state, sizes[r, 0], seen)
            state = _skip_permutation(state, sizes[r, 1], seen)
            symbols, first, last, step, bps = fsk[r, 0], fsk[r, 1], fsk[r, 2], fsk[r, 3], fsk[r, 4]
            bins = last - first + 1
            choices = bins // step + 1 if step > 1 else bins
            for i in range(symbols - 1):
                state, d = _draw(state, choices)
                hops[i] = first + (1 if (step > 1 and i % 2 == 0) else 0) + step * d
            for p in range(24):
                state, d = _draw(state, 8)
                values[p] = ((1 << bps) // 8) * d
        first, last, step = fsk[levels - 1, 1], fsk[levels - 1, 2], fsk[levels - 1, 3]
        nbins = last - first + 1
        want = np.zeros(24, np.int64)
        for p in range(24):
            want[p] = (first + (hops[pilot_at[p]] + step * values[p] - first) % nbins) * oversample
        best = 0
        for j in range(positions):
            hits = 0
            for p in range(24):
                o = observed[p, j]
                if o >= 0 and abs(o - want[p]) <= 3:
                    hits += 1
            if hits > best:
                best = hits
        out[mix] = best
    return out


def score_table_states(number, tone, clear):
    """Pilot agreement of each of the 65,536 seedable states for level `number` (1 to 3)."""
    rows = ROWS_500[:number]
    pilot_at = np.array(fsk_other(Rnd(), rows[-1])[1], np.int64)           # where the pilots sit does not depend on the seed
    span = len(tone) - STEPS * (rows[-1][1] - 1)
    if span <= 0:
        return np.zeros(65536, np.int32)
    # Only instants where tones sit at most of the pilot positions can be the start of a frame.
    present = np.zeros(span, np.int16)
    for at in pilot_at:
        present += clear[STEPS * at:STEPS * at + span]
    starts = np.nonzero(present >= 16)[0]
    if len(starts) > 40000:
        starts = starts[np.argsort(-present[starts], kind="stable")[:40000]]
    if not len(starts):
        return np.zeros(65536, np.int32)
    observed = np.full((24, len(starts)), -1, np.int64)
    for p, at in enumerate(pilot_at):
        index = starts + STEPS * at
        observed[p] = np.where(clear[index], tone[index], -1)
    sizes = np.array([[coded_bits(r), info_bits(r)] for r in rows], np.int64)
    fsk = np.array([[r[1], r[3], r[4], r[5], r[6]] for r in rows], np.int64)
    return _score_table_states(sizes, fsk, pilot_at, observed, RESET_LOW_BYTE, OVERSAMPLE)


def learn_seeds(x, say, keep=None):
    """Finds both seed states from the recording. Returns (table state, whitening state) or None.

    Pilots alone do not single out the table seed: tables are drawn by
    rejection, so seed states a few hundred draws apart finish their
    interleavers on the same draw and share the hop pattern and pilots that
    follow. They differ in the interleavers, so each tied candidate is used to
    decode the frames, and only the true one yields bits for which some
    whitening seed makes the checksums pass."""
    _TONES.clear()
    for number in (1, 2, 3):
        row = ROWS_500[number - 1]
        _step(number - 1, 3, f"finding the seeds: 65,536 candidates against level {number} frames")
        tone, clear = strongest_tone(x, row)
        hits = score_table_states(number, tone, clear)
        if keep is not None:
            keep["hits"], keep["level"] = hits, number            # for the display: how every candidate scored
        best = int(hits.max())
        tied = [RESET_LOW_BYTE | (int(mix) << 8) for mix in np.nonzero(hits == best)[0]]
        others = int(hits[hits < best].max()) if (hits < best).any() else 0
        say(f"  level {number} pilots: {len(tied)} of 65,536 table seed states line up {best} of 24 (the rest at most {others})")
        if best < 18 or len(tied) > 400:
            continue
        level = build_levels(number, tied[0])[number]
        power, lo = tone_power(x, level)
        bins = tone_bins(level)
        positions = find_positions(power, lo, bins, level)[:8]
        if len(positions) < 2:
            say(f"  level {number}: {len(positions)} frame position(s); two frames are needed to settle the seeds")
            continue
        answers = []
        for state in tied:
            candidate = build_levels(number, state)[number]
            decoded = [decode_at(power, lo, bins, candidate, None, start, offset, raw=True) for start, offset, _ in positions]
            for order in (0, 1):
                states, passed = crc_pass([d[order] for d in decoded], candidate.k)
                top = int(passed.max())
                if top < 2:
                    continue
                # The checksum is linear: a wrong whitening sequence that differs
                # from the right one by a valid checksum word passes on every
                # frame of this length. The frame layout settles it: a payload
                # shorter than the frame is followed by 0x14, one marker byte
                # and zeros, and only the true whitening leaves those zeros zero.
                for white_state in states[passed == top]:
                    white = whitening(candidate.frame_bytes * 8, int(white_state))
                    tidy = 0
                    for d in decoded:
                        frame = np.packbits(d[order] ^ white).tobytes()
                        if crc16(frame[:-2]) != int.from_bytes(frame[-2:], "big"):
                            continue
                        field, control = frame[:-3], frame[-3]
                        if control & 1:                                   # full frame: no padding to judge by
                            continue
                        limit = len(field) - (1 if control & 2 else 0)     # a next-level byte sits last
                        end = field.rfind(b"\x14", 0, limit)
                        if end >= 0 and not any(field[end + 2:limit]):
                            tidy += 1
                    answers.append((tidy, top, state, int(white_state)))
        answers.sort(reverse=True)
        if answers and answers[0][0] >= 2 and (len(answers) == 1 or answers[0][0] > answers[1][0]):
            tidy, top, table_state, white_state = answers[0]
            say(f"  of those {len(tied)} table seeds and {len(answers)} seed pairs that pass the checksums, one also leaves the frames' padding empty ({tidy} of {len(positions)} frames)")
            return table_state, white_state
        same = [a for a in answers if a[:2] == answers[0][:2]] if answers and answers[0][0] >= 2 else []
        if same and len({a[3] for a in same}) == 1:
            # Several table seeds decode every frame identically: they differ only
            # in the tables of earlier levels, which this recording does not exercise.
            def smallest(state):
                numbers = seeding_numbers(state)
                return numbers[0] if numbers else 1 << 30
            chosen = min(same, key=lambda a: smallest(a[2]))
            say(f"  {len(same)} table seeds give identical level {number} tables and all decode the frames ({chosen[1]} of {len(positions)});"
                f" they differ only below level {number}, which this recording cannot settle. Using the one with the smallest seeding number.")
            return chosen[2], chosen[3]
        say(f"  level {number}: the tie could not be settled; best seed pairs (frames with empty padding, frames passing): {[(a[0], a[1]) for a in answers[:4]]}")
    return None


def crc_pass(frames_bits, k):
    """For each of the 65,536 candidate whitening states: how many of the
    decoded frames have a valid checksum once that whitening is removed."""
    states = (np.arange(1 << 16, dtype=np.int64) << 8) | RESET_LOW_BYTE
    usable = len(frames_bits[0])
    white = np.zeros((1 << 16, usable), np.uint8)
    s = states.copy()
    for i in range(usable):
        s = (s * 0xFD43FD + 0xC39EC3) & 0xFFFFFF
        white[:, i] = s >> 23
    passed = np.zeros(1 << 16, np.int32)
    for bits in frames_bits:
        plain = np.packbits(white ^ bits[None, :], axis=1).astype(np.int64)      # (65536, bytes)
        crc = np.full(1 << 16, 0xFFFF, np.int64)
        for j in range(plain.shape[1] - 2):
            crc ^= plain[:, j] << 8
            for _ in range(8):
                crc = np.where(crc & 0x8000, (crc << 1) ^ 0x1021, crc << 1) & 0xFFFF
        passed += (crc ^ 0xFFFF) == ((plain[:, -2] << 8) | plain[:, -1])
    return states, passed


def find_positions(power, lo, bins, level):
    """Frame positions by pilot alignment: (start step, frequency offset, pilots matched), best first."""
    symbols = level.symbols - 1
    pilots, values = np.array(level.pilot_at), np.array(level.pilot_value)
    last_start = power.shape[0] - STEPS * symbols
    if last_start <= 0:
        return []
    starts = np.arange(last_start)
    span = int(round(60.0 / (3000.0 / level.sps) * OVERSAMPLE))
    best_hits = np.zeros(last_start, np.int16)
    best_energy = np.zeros(last_start, np.float32)
    best_offset = np.zeros(last_start, np.int16)
    for offset in range(-span, span + 1):
        cols = bins[pilots] * OVERSAMPLE - lo + offset
        hits = np.zeros(last_start, np.int16)
        energy = np.zeros(last_start, np.float32)
        for p in range(len(pilots)):
            e = power[starts + STEPS * pilots[p]][:, cols[p]]
            hits += e.argmax(1) == values[p]
            energy += e[:, values[p]] / (e.sum(1) + 1e-20)
        better = (hits > best_hits) | ((hits == best_hits) & (energy > best_energy))
        best_hits[better], best_energy[better], best_offset[better] = hits[better], energy[better], offset
    score = best_hits.astype(np.float32) + best_energy / 24.0
    out, taken = [], []
    for start in np.argsort(-score):
        if best_hits[start] < 14:
            break
        if any(abs(int(start) - t) < STEPS * symbols // 2 for t in taken):
            continue
        taken.append(int(start))
        out.append((int(start), int(best_offset[start]), int(best_hits[start])))
    return out

# ------------------------------------------------------------------ PSK levels

PSK_POINTS = {1: [1, -1], 2: [1, 1j, -1j, -1],
              3: [1, np.exp(0.25j * np.pi), np.exp(0.75j * np.pi), 1j, np.exp(-0.25j * np.pi), -1j, -1, np.exp(-0.75j * np.pi)]}
MARKER_SHIFT = 0                  # a marker position v from the table is frame symbol v (found by test: sync is exact only then)


@lru_cache(maxsize=16)
def psk_phasors(white_state):
    """The PSK phase table: 13 carriers by 471 symbols, drawn from the whitening seed's own stream."""
    rnd = Rnd().at(white_state)
    table = np.zeros((13, 471))
    for lo, hi in ((0, 411), (411, 471)):
        for c in range(13):
            for sym in range(lo, hi):
                table[c, sym] = rnd.draw(129)
    return np.exp(2j * np.pi * table / 128.0)


def pulse(span):
    if span == 0.5:                                          # raised cosine, one symbol wide
        n = np.arange(-16, 17)
        x = n / 16.0
        with np.errstate(divide="ignore", invalid="ignore"):
            h = np.sin(np.pi * x) * np.cos(np.pi * x) / (np.pi * x * (1 - 4 * x * x))
        h[n == 0], h[np.abs(n) == 8] = 1.0, 0.5
        return h
    reach = int(32 * span)
    n = np.arange(-reach, reach + 1)
    x = n / 32.0
    with np.errstate(divide="ignore", invalid="ignore"):
        h = 4 * x * np.cos(2 * np.pi * x) / (np.pi * x * (1 - 16 * x * x))
    h[n == 0] = 4 / np.pi
    h[np.abs(n) == 8] = (1 / np.sqrt(2)) * ((1 + 2 / np.pi) * np.sin(np.pi / 4) + (1 - 2 / np.pi) * np.cos(np.pi / 4))
    return h


def carrier_delays(count):
    if count == 3:
        return [0, 11, 21]
    return [16 if c % 2 else 0 for c in range(count)]


class Spectrum:
    """Brings any carrier of the recording to a 3000 Hz complex baseband. The audio's
    spectrum is taken once; each carrier is then the 3000 Hz of it around that carrier,
    turned back into samples."""

    def __init__(self, x):
        self.x = x[:len(x) // 16 * 16]
        self.all = np.fft.fft(self.x)
        self.seen = {}

    def baseband(self, center_hz):
        if center_hz not in self.seen:
            n, m = len(self.x), len(self.x) // 16
            k = int(round(center_hz * n / 48000.0))
            part = np.zeros(m, complex)
            half = m // 2
            part[:half] = self.all[np.arange(k, k + half) % n]         # the carrier and above it
            part[m - half:] = self.all[np.arange(k - half, k) % n]     # below it (wrapping past zero for low carriers)
            self.seen[center_hz] = 2.0 * np.fft.ifft(part) * (m / n)
        return self.seen[center_hz]


def psk_receive(spectrum, level, phasors, white, say=None):
    """Finds and decodes frames of one PSK level. Returns [(seconds, offset Hz, sync quality, frame)]."""
    symbols = level.symbols - 1
    h = pulse(level.span)
    delays = carrier_delays(level.carriers)
    filtered = []
    for c, fc in enumerate(level.freqs):
        base = spectrum.baseband(fc)
        filtered.append(signal.oaconvolve(base, h[::-1].conj(), "same"))
    length = len(filtered[0])
    last = length - 32 * symbols - 32
    if last <= 0:
        return []
    # Sync: at a marker the differential symbol repeats, so after removing the
    # phase table the product with the previous symbol is real and positive. A
    # tuning error turns all those products by the same angle, so their sum
    # stays coherent and its angle gives the error.
    total = np.zeros(last, complex)
    count = 0
    for c in range(level.carriers):
        y, d = filtered[c], delays[c]
        for v in level.markers[c]:
            s = v - MARKER_SHIFT
            a = y[d + 32 * s:d + 32 * s + last] * phasors[c, s]
            b = y[d + 32 * (s - 1):d + 32 * (s - 1) + last] * phasors[c, s - 1]
            z = a * np.conj(b)
            # Each marker counts once, whatever its strength: a short burst that
            # lights up one or two markers must not look like a whole frame.
            total += z / (np.abs(z) + 1e-20)
            count += 1
    quality = np.abs(total) / count
    frames, taken = [], []
    for start in np.argsort(-quality)[:4000]:
        if quality[start] < 0.5:
            break
        if any(abs(int(start) - t) < 32 * symbols // 2 for t in taken):
            continue
        turn = total[start] / (abs(total[start]) + 1e-20)             # e^(j*angle) of the tuning error per symbol
        frame = psk_decode(filtered, delays, level, phasors, white, int(start), turn)
        taken.append(int(start))
        if frame is not None:
            offset_hz = np.angle(turn) / (2 * np.pi * 32 / 3000.0)
            frames.append((start / 3000.0, offset_hz, float(quality[start]), frame))
    return sorted(frames)


def psk_decode(filtered, delays, level, phasors, white, start, turn):
    symbols = level.symbols - 1
    points = np.array(PSK_POINTS[level.bps])
    labels = np.arange(len(points))
    soft_all = []
    for c in range(level.carriers):
        idx = start + delays[c] + 32 * np.arange(symbols)
        d = filtered[c][idx] * phasors[c, :symbols]
        z = d[1:] * np.conj(d[:-1]) * np.conj(turn)                   # steps into symbols 1 .. symbols - 1
        z = z / (np.mean(np.abs(z)) + 1e-20)
        data = np.ones(symbols - 1, bool)
        for v in level.markers[c]:
            data[v - MARKER_SHIFT - 1] = False
        z = z[data]
        metric = (z[:, None] * np.conj(points)[None, :]).real          # (cells, points)
        soft = np.zeros((len(z), level.bps))
        for b in range(level.bps):
            one = ((labels >> (level.bps - 1 - b)) & 1) == 1
            soft[:, b] = metric[:, one].max(1) - metric[:, ~one].max(1)
        soft_all.append(soft.reshape(-1))
    received = np.concatenate(soft_all)[:level.n]
    if len(received) < level.n:
        return None
    coded = np.zeros(level.n)
    coded[level.channel] = received
    bits = turbo_decode(coded, level)
    usable = level.frame_bytes * 8
    frame = np.packbits(bits[:usable] ^ white[:usable]).tobytes()
    if crc16(frame[:-2]) == int.from_bytes(frame[-2:], "big"):
        return frame
    return None

# ------------------------------------------------------------------ OFDM levels

OFDM_HOP = 64                      # timing grid in samples; the 128-sample prefix absorbs the rest
OFDM_STRIDE = 1152 // OFDM_HOP     # one symbol (1024 + 128 samples) in grid steps
OFDM_MARKER_SHIFT = 2              # a marker position v from the table is frame row v - 2 (found by test: sync is exact only then)


@lru_cache(maxsize=16)
def ofdm_phasors(white_state):
    """The OFDM phase table, 128 bins by 469 symbols, taken in order from the
    65,000-value data table (the whitening seed's own stream)."""
    rnd = Rnd().at(white_state)
    data = [rnd.draw(129) for _ in range(65000)]
    table, at = np.zeros((128, 469)), 0
    for lo, hi in ((0, 409), (409, 469)):
        for b in range(128):
            table[b, lo:hi] = data[at:at + hi - lo]
            at += hi - lo
    return np.exp(2j * np.pi * table / 128.0)


def ofdm_grid(x, first, count):
    """FFT of every 1024-sample window on the timing grid, for the bins in use: (steps, count) complex64."""
    steps = (len(x) - 1024) // OFDM_HOP
    out = np.zeros((steps, count), np.complex64)
    index = np.arange(1024)
    for start in range(0, steps, 4096):
        stop = min(steps, start + 4096)
        frames = x[(np.arange(start, stop) * OFDM_HOP)[:, None] + index[None, :]]
        out[start:stop] = np.fft.rfft(frames, axis=1)[:, first:first + count]
    return out


def ofdm_receive(grids, x, level, phasors, white, mode="loop"):
    """Finds and decodes frames of one OFDM level with PSK cells. Returns [(seconds, offset Hz, sync, frame)]."""
    key = (level.first, level.carriers)
    if key not in grids:
        grids[key] = ofdm_grid(x, level.first, level.carriers)
    grid = grids[key]
    rows = level.symbols - 1
    p = phasors[level.first:level.first + level.carriers, :rows].T          # (rows, carriers)
    last = grid.shape[0] - OFDM_STRIDE * rows
    if last <= 0:
        return []
    total = np.zeros(last, complex)
    count = 0
    pilot_map = qam_layout(level)[0] if level.qam else None
    for c in range(level.carriers):
        for v in level.markers[c]:
            r = v - OFDM_MARKER_SHIFT
            if pilot_map is not None and pilot_map[r, c]:
                continue                                              # this cell is a pilot, not a repeated cell
            a = grid[OFDM_STRIDE * r:OFDM_STRIDE * r + last, c] * p[r, c]
            b = grid[OFDM_STRIDE * (r - 1):OFDM_STRIDE * (r - 1) + last, c] * p[r - 1, c]
            z = a * np.conj(b)
            total += z / (np.abs(z) + 1e-20)
            count += 1
    quality = np.abs(total) / count
    frames, taken = [], []
    for start in np.argsort(-quality)[:4000]:
        if quality[start] < 0.5:
            break
        if any(abs(int(start) - t) < OFDM_STRIDE * rows // 2 for t in taken):
            continue
        taken.append(int(start))
        turn = total[start] / (abs(total[start]) + 1e-20)
        cells = grid[start + OFDM_STRIDE * np.arange(rows)] * p                 # (rows, carriers), phase table removed
        if level.qam:
            frame, how = ofdm_decode_qam(cells, level, white, turn), "plain"
        else:
            frame, how = ofdm_decode(cells, level, white, turn), "plain"
        if frame is None and mode != "plain" and not level.qam:
            frame, how = ofdm_decode_improved(cells, level, white, turn, exchanges=0 if mode == "trellis" else 4)
        if frame is not None:
            offset_hz = np.angle(turn) / (2 * np.pi * 1152 / 48000.0)
            frames.append((start * OFDM_HOP / 48000.0, offset_hz, float(quality[start]), frame, how))
    return sorted(frames)


def ofdm_soft(cells, level, turn):
    """Plain differential demodulation: one soft value per coded bit, carrier by carrier."""
    points = np.array(PSK_POINTS[level.bps])
    labels = np.arange(len(points))
    z = cells[1:] * np.conj(cells[:-1]) * np.conj(turn)                         # (rows - 1, carriers)
    out = []
    for c in range(level.carriers):
        data = np.ones(z.shape[0], bool)
        for v in level.markers[c]:
            data[v - OFDM_MARKER_SHIFT - 1] = False
        zc = z[data, c]
        zc = zc / (np.mean(np.abs(zc)) + 1e-20)
        metric = (zc[:, None] * np.conj(points)[None, :]).real
        soft = np.zeros((len(zc), level.bps))
        for b in range(level.bps):
            one = ((labels >> (level.bps - 1 - b)) & 1) == 1
            soft[:, b] = metric[:, one].max(1) - metric[:, ~one].max(1)
        out.append(soft.reshape(-1))
    return np.concatenate(out)


def ofdm_decode(cells, level, white, turn):
    received = ofdm_soft(cells, level, turn)
    if len(received) < level.n - 4:
        return None
    coded = np.zeros(level.n)
    usable_n = min(level.n, len(received))
    coded[level.channel[:usable_n]] = received[:usable_n]
    bits = turbo_decode(coded, level)
    usable = level.frame_bytes * 8
    frame = np.packbits(bits[:usable] ^ white[:usable]).tobytes()
    if crc16(frame[:-2]) == int.from_bytes(frame[-2:], "big"):
        return frame
    return None

# ------------------------------------------------------------------ QAM levels

def qam_points(bps):
    if bps == 4:
        axis = [-0.7778175, -0.2592725, 0.7778175, 0.2592725]
        return np.array([axis[v >> 2] + 1j * axis[v & 3] for v in range(16)])
    a = [0.2121320, 0.6363961, 1.0606602]
    first = np.array([a[i] + 1j * a[q] for i, q in ((0, 0), (1, 0), (1, 2), (2, 0), (0, 1), (1, 1), (0, 2), (2, 1))])
    return np.concatenate([first, np.conj(first), -np.conj(first), -first])


def qam_layout(level):
    """(pilot, marker) boolean maps, each (rows, carriers). A pilot cell is the
    known value 1: even bins on symbols with s mod 8 = 2, odd bins with
    s mod 8 = 3, where s = row + 2. A pilot takes precedence over a marker."""
    rows = level.symbols - 1
    s = np.arange(rows)[:, None] + 2
    bins = level.first + np.arange(level.carriers)[None, :]
    pilot = ((s % 8 == 2) & (bins % 2 == 0)) | ((s % 8 == 3) & (bins % 2 == 1))
    marker = np.zeros((rows, level.carriers), bool)
    for c in range(level.carriers):
        for v in level.markers[c]:
            marker[v - OFDM_MARKER_SHIFT, c] = True
    return pilot, marker & ~pilot


def ofdm_decode_qam(cells, level, white, turn):
    """Absolute demodulation against the pilot cells: the channel is read at
    the pilots, interpolated along each subcarrier, and divided out."""
    rows = cells.shape[0]
    pilot, marker = qam_layout(level)
    y = cells * (np.conj(turn) ** np.arange(rows))[:, None]
    points = qam_points(level.bps)
    labels = np.arange(len(points))
    index = np.arange(rows)
    soft_all, errors = [], []
    equalized = np.zeros_like(y)
    weight = np.zeros(y.shape)
    for c in range(level.carriers):
        at = np.nonzero(pilot[:, c])[0]
        h = np.interp(index, at, y[at, c].real) + 1j * np.interp(index, at, y[at, c].imag)
        equalized[:, c] = y[:, c] / (h + 1e-20)
        weight[:, c] = np.abs(h) ** 2
    data = ~(pilot | marker)
    nearest = points[np.abs(equalized[..., None] - points).argmin(-1)]
    noise = float(np.mean(weight[data] * np.abs(equalized[data] - nearest[data]) ** 2)) + 1e-12
    for c in range(level.carriers):
        e, w = equalized[data[:, c], c], weight[data[:, c], c]
        distance = np.abs(e[:, None] - points[None, :]) ** 2 * (w[:, None] / noise)
        soft = np.zeros((len(e), level.bps))
        for b in range(level.bps):
            one = ((labels >> (level.bps - 1 - b)) & 1) == 1
            soft[:, b] = distance[:, ~one].min(1) - distance[:, one].min(1)
        soft_all.append(soft.reshape(-1))
    received = np.concatenate(soft_all)
    usable_n = min(level.n, len(received))
    if usable_n < level.n - 8:
        return None
    coded = np.zeros(level.n)
    coded[level.channel[:usable_n]] = received[:usable_n]
    return frame_from(turbo_decode(coded, level), level, white)


# ------------------------------------------------------------------ improved OFDM receiver

def _logsumexp(a, axis):
    return logsumexp(a, axis=axis)


def _block_mean(a, rows, cols):
    """Mean over a (rows x cols) block around every cell, edges repeated."""
    return uniform_filter(a, size=(rows, cols), mode="nearest")


def trellis_demod(cells, level, turn, prior=None, leak=0.06, block=(9, 3)):
    """Forward-backward demodulation of differential PSK on the OFDM grid.

    The unknown phase of each subcarrier is carried as a quantized state, 
    so every symbol is judged against the whole run of its carrier and
    not only its predecessor. Signal strength and noise are
    estimated over small blocks of the grid, because over a whole fading
    burst the strength is not constant. `prior` holds beliefs about the coded
    bits from the decoder (in this function's output order); the output then
    excludes each bit's own prior, so the two can be exchanged repeatedly.
    Returns one soft value per coded bit, carrier by carrier."""
    q = 2 ** level.bps
    levels = 32 if q <= 4 else 64
    stride = levels // q
    rows, carriers = cells.shape
    steps = rows - 1
    y = cells * (np.conj(turn) ** np.arange(rows))[:, None]            # remove the common tuning error
    power = np.abs(y) ** 2
    m2, m4 = _block_mean(power, *block), _block_mean(power ** 2, *block)
    gain = np.sqrt(np.clip(2 * m2 * m2 - m4, 0, None))
    noise = max(float(np.median(np.clip(m2 - gain, 0, None))), 1e-6 * float(power.mean()))
    amplitude = np.sqrt(np.clip(m2 - noise, 0, None) + 1e-9 * power.mean())
    theta = np.exp(-2j * np.pi * np.arange(levels) / levels)
    like = (2.0 * amplitude / noise)[:, :, None] * (y[:, :, None] * theta[None, None, :]).real     # (rows, carriers, levels)
    points = np.array(PSK_POINTS[level.bps])
    turn_of = np.round(np.angle(points) / (2 * np.pi / q)).astype(int) % q          # phase step of every bit pattern
    pattern_of = np.argsort(turn_of)                                                # bit pattern of every phase step
    marker = np.zeros((steps, carriers), bool)
    for c in range(carriers):
        for v in level.markers[c]:
            marker[v - OFDM_MARKER_SHIFT - 1, c] = True
    bit_of = np.array([[(v >> (level.bps - 1 - b)) & 1 for b in range(level.bps)] for v in range(q)])   # (patterns, bits)
    step_prior = np.zeros((steps, carriers, q))
    bit_prior = np.zeros((steps, carriers, level.bps))
    if prior is not None:
        at = 0
        for c in range(carriers):
            n = int((~marker[:, c]).sum())
            bit_prior[~marker[:, c], c] = prior[at:at + n * level.bps].reshape(n, level.bps)
            at += n * level.bps
        by_pattern = bit_prior @ bit_of.T                                           # (steps, carriers, patterns)
        step_prior = by_pattern[:, :, pattern_of]
        step_prior -= step_prior.max(-1, keepdims=True)
    stay, move = np.log(1 - 2 * leak), np.log(leak)

    def wander(a):
        return _logsumexp(np.stack([a + stay, np.roll(a, 1, -1) + move, np.roll(a, -1, -1) + move]), 0)

    def over_steps(a, t, sign):
        return _logsumexp(np.stack([np.roll(a, sign * k * stride, -1) + step_prior[t, :, k, None] for k in range(q)]), 0)

    alpha = np.zeros_like(like)
    alpha[0] = like[0]
    for t in range(1, rows):
        moved = np.where(marker[t - 1][:, None], alpha[t - 1], over_steps(alpha[t - 1], t - 1, 1))
        alpha[t] = like[t] + wander(moved)
        alpha[t] -= alpha[t].max(-1, keepdims=True)
    beta = np.zeros_like(like)
    ahead = np.zeros_like(like)
    for t in range(rows - 1, 0, -1):
        ahead[t] = wander(like[t] + beta[t])
        beta[t - 1] = np.where(marker[t - 1][:, None], ahead[t], over_steps(ahead[t], t - 1, -1))
        beta[t - 1] -= beta[t - 1].max(-1, keepdims=True)
    post = np.stack([_logsumexp(alpha[:-1] + np.roll(ahead[1:], -k * stride, -1), -1) for k in range(q)], -1) + step_prior
    by_pattern = post[:, :, turn_of]                                                # (steps, carriers, patterns)
    soft = np.zeros((steps, carriers, level.bps))
    for b in range(level.bps):
        one = bit_of[:, b] == 1
        soft[:, :, b] = _logsumexp(by_pattern[:, :, one], -1) - _logsumexp(by_pattern[:, :, ~one], -1)
    soft -= bit_prior
    return np.concatenate([soft[~marker[:, c], c].reshape(-1) for c in range(carriers)])


def frame_from(bits, level, white):
    usable = level.frame_bytes * 8
    frame = np.packbits(bits[:usable] ^ white[:usable]).tobytes()
    return frame if crc16(frame[:-2]) == int.from_bytes(frame[-2:], "big") else None


def ofdm_decode_improved(cells, level, white, turn, exchanges=4, strength=0.35):
    """The improved demodulator, then up to `exchanges` rounds in which the
    decoder's beliefs go back to the demodulator. Returns (frame, stage) where
    stage says what it took: "trellis" or "trellis + n exchanges"."""
    prior = None
    for round_ in range(exchanges + 1):
        received = trellis_demod(cells, level, turn, prior)
        usable_n = min(level.n, len(received))
        coded = np.zeros(level.n)
        coded[level.channel[:usable_n]] = received[:usable_n]
        bits, belief = turbo_decode(coded, level, feedback=True)
        frame = frame_from(bits, level, white)
        if frame is not None:
            return frame, "trellis" if round_ == 0 else f"trellis + {round_} exchange{'s' if round_ > 1 else ''}"
        prior = np.zeros(len(received))
        prior[:usable_n] = strength * belief[level.channel[:usable_n]]
    return None, None

# ------------------------------------------------------------------ control frames

CONTROL_FORMATS = {0: (31, 1), 1: (15, 1), 2: (7, 2)}        # codeword symbols and tones per symbol
FAMILIES = {1: (2, 50), 2: (5, 29), 3: (6, 22)}               # comb bases and first base bin of each tone family
INVERSE_STEP = pow(0xFD43FD, -1, 1 << 24)
CODE_NAMES = {1: "ACK, stay at level", 2: "NACK (frame lost)", 3: "QRT (disconnect, Morse ID follows)", 5: "ACK, up 2 levels",
              6: "ACK, down 1 level", 7: "ACK, up 1 level", 8: "ACK, up 3 levels", 9: "ACK, up 4 levels",
              10: "ACK of the second frame only", 11: "ACK of the first frame only", 12: "ACK request (bit 0)",
              13: "ACK request (bit 1)", 14: "GO AHEAD (turn granted)", 19: "NACK, transmission missed",
              21: "NO TRAFFIC", 43: "REJECT or connect reply 2750 Hz level 3", 46: "QRT without Morse ID",
              49: "BREAK", 50: "IDLE"}
for _level in range(1, 5):
    CODE_NAMES[14 + _level] = f"CONNECT REPLY 2300 Hz, first level {_level}"
    CODE_NAMES[21 + _level] = f"CONNECT REPLY 500 Hz, first level {_level}"
    CODE_NAMES.setdefault(40 + _level, f"CONNECT REPLY 2750 Hz, first level {_level}")
for _level in range(1, 8):
    CODE_NAMES[50 + _level] = f"START LEVEL {_level}"
for _alias in range(5):
    CODE_NAMES[26 + _alias] = f"CONNECT REQUEST 2300 Hz (callsign {_alias + 1} of the called station)"
    CODE_NAMES[31 + _alias] = f"CONNECT REQUEST 500 Hz (callsign {_alias + 1} of the called station)"
    CODE_NAMES[36 + _alias] = f"CONNECT REQUEST 2750 Hz (callsign {_alias + 1} of the called station)"
CONNECT_REQUEST = {26: (2300, 0, 2), 31: (500, 7, 1), 36: (2750, 8, 2)}     # first code: bandwidth, seed term, tone family
SIDE = {"caller": 50, "answerer": 278}
CONNECT_SIDE = {"caller": 850, "answerer": 1078}


def step_back(state, count=1):
    for _ in range(count):
        state = ((state - 0xC39EC3) * INVERSE_STEP) & 0xFFFFFF
    return state


def draw_codeword(rnd, fmt, family):
    """One control codeword: per symbol, distinct comb bases, then a tone an even step above each base
    (one bin higher on even-numbered symbols outside family 1)."""
    symbols, tones = CONTROL_FORMATS[fmt]
    count, first = FAMILIES[family]
    out = []
    for i in range(symbols):
        bases = []
        while len(bases) < tones:
            base = rnd.draw(count) * 14 + first
            if base not in bases:
                bases.append(base)
        odd = 1 if (i % 2 == 0 and family != 1) else 0            # codeword index 0 is symbol 2
        out.append([base + odd + 2 * rnd.draw(7) for base in bases])
    return out


def code_family(code, session_family):
    if 15 <= code <= 18 or 26 <= code <= 30 or 36 <= code <= 40:
        return 2
    if 22 <= code <= 25 or 31 <= code <= 35:
        return 1
    if 41 <= code <= 44:
        return 3
    return session_family


def session_book(link_seed, side, session_family, connect_seed=None):
    """The control codewords one side of a session transmits: {(format, code): codeword}.
    Codes that depend on fixed broadcast seeds (KISS and CQ) and on the called station's
    other callsigns are left out; BREAK and IDLE are included once the caller's hash is known."""
    book = {}
    for fmt in (0, 1, 2):
        off = fmt + SIDE[side]
        rnd = Rnd().reseed(link_seed + 10 + off)
        usable = True
        for code in range(1, 59):
            for first, (_, term, _) in CONNECT_REQUEST.items():
                if first <= code < first + 5:
                    usable = code == first                         # only the first callsign's request can be drawn
                    rnd.reseed(link_seed + off + term)
            if code == 41:
                rnd.reseed(link_seed + 300 + off); usable = True
            elif code in (47, 48, 58):
                usable = False                                     # drawn from fixed broadcast seeds
            elif code == 51:
                rnd.reseed(link_seed + 1500 + off); usable = True
            family = session_family if code == 45 else code_family(code, session_family)
            codeword = draw_codeword(rnd, fmt, family)
            if usable and code not in (45, 47, 48, 49, 50, 58) and code in CODE_NAMES:
                book[(fmt, code)] = codeword
        if connect_seed is not None:
            rnd = Rnd().reseed(fmt + connect_seed + CONNECT_SIDE[side])
            for code in (49, 50):
                book[(fmt, code)] = draw_codeword(rnd, fmt, session_family)
    return book


def station_hash(callsign):
    """24 bits: the checksum of the callsign text, with the high byte of the checksum of its last three characters above it."""
    text = callsign.upper().encode()
    return ((crc16(text[-3:]) >> 8) << 16) | crc16(text)


_SEEDED = None


def reseed_arguments(state, limit=1500):
    """Every x for which a reseed with x leaves the generator in `state`."""
    global _SEEDED
    if _SEEDED is None:
        _SEEDED = {}
        for n in range(32768):
            _SEEDED.setdefault(Rnd().seeded(n).state, []).append(n)
    out = []
    for burn in range(1, limit + 1):
        state = step_back(state)
        for n in _SEEDED.get(state, ()):
            out.append((burn - 1) * 32768 + n)
    return out


class ControlTrack:
    """The strongest tone of every eighth of a control symbol, on the 23.4 Hz grid, bins 20 to 108."""

    def __init__(self, x):
        probe = Level.__new__(Level)
        probe.sps, probe.first, probe.last = 128, 24, 104
        self.power, self.lo = tone_power(x, probe)
        self.top = self.power.argmax(1) + self.lo
        peak = self.power.max(1)
        self.clear = peak > 8.0 * np.median(self.power, axis=1)
        self.offset = np.zeros(len(self.top), np.int16)
        # Tuning error in quarter bins, taken where it makes a run of tones sit on the grid.
        best = np.zeros(len(self.top))
        kernel = np.ones(STEPS * 12)
        for offset in sorted(range(-8, 9), key=abs):              # the smallest error that fits wins a tie
            on_grid = self.clear & ((self.top - offset) % OVERSAMPLE == 0)
            score = np.round(signal.oaconvolve(on_grid.astype(float), kernel, "same"))
            better = score > best
            best[better], self.offset[better] = score[better], offset

    def tone(self, step):
        """Bin of the tone at one step, or -1."""
        if step < 0 or step >= len(self.top) or not self.clear[step]:
            return -1
        value = self.top[step] - self.offset[step]
        return int(round(value / OVERSAMPLE)) if abs((value + 2) % OVERSAMPLE - 2) <= 1 else -1

    def has(self, step, bin_, offset):
        """Is there a clear tone in this bin at this step (used to look for a known codeword)?"""
        if step < 0 or step >= self.power.shape[0]:
            return False
        col = bin_ * OVERSAMPLE - self.lo + offset
        row = self.power[step]
        return 0 < col < len(row) - 1 and row[col - 1:col + 2].max() > 6.0 * np.median(row)


@njit(cache=True, parallel=True)
def _window_search(tones, count, first, outside_family_one, first_index_even, allowed):
    best_state = np.full(256, -1, np.int64)
    best_match = np.full(256, -1, np.int64)
    n = len(tones)
    for chunk in prange(256):
        top_state, top_match = -1, -1
        for origin in range(chunk << 16, (chunk + 1) << 16):
            state, match, missed = origin, 0, 0
            for i in range(n):
                state, base = _draw(state, count)
                state, step = _draw(state, 7)
                want = tones[i]
                if want >= 0:
                    odd = 1 if (outside_family_one and ((i % 2 == 0) == first_index_even)) else 0
                    if first + 14 * base + odd + 2 * step == want:
                        match += 1
                    else:
                        missed += 1
                        if missed > allowed:
                            break                              # nearly every state stops here, on its first or second symbol
            if missed <= allowed and match > top_match:
                top_state, top_match = origin, match
        best_state[chunk], best_match[chunk] = top_state, top_match
    k = int(np.argmax(best_match))
    return best_state[k], best_match[k]


def window_state(tones, family, first_index_even):
    """Generator state at the start of a run of single-tone codeword symbols, by trying all 2**24.
    At most one of the symbols may disagree. Returns (state, symbols matched)."""
    count, first = FAMILIES[family]
    state, matched = _window_search(np.array(tones, np.int64), count, first, family != 1, bool(first_index_even), 1)
    return int(state), int(matched)


def find_control_frames(track, busy, say=None, max_searches=240):
    """Single-tone control frames (formats 0 and 1, any tone family), with no codeword known in advance.
    Returns [(step, format, family, generator state at the codeword's start, symbols matched)]."""
    steps = len(track.top)
    tones_at = lambda step, n: [track.tone(step + STEPS * i) for i in range(n)]
    clear12 = signal.oaconvolve(track.clear.astype(float), np.ones(1), "same")
    found, covered, searches, known = [], [], 0, {}
    window = 12
    step = 0
    while step < steps - STEPS * window:
        when = step * (2048 // STEPS) / 48000.0
        if any(lo <= step <= hi for lo, hi in covered) or any(lo - 0.2 < when < hi for lo, hi in busy):
            step += STEPS
            continue
        tones = tones_at(step, window)
        if sum(t >= 0 for t in tones) < window or sum(a != b for a, b in zip(tones, tones[1:])) < 7:
            step += 1
            continue
        parities = [t % 2 for t in tones]
        if all(p == 0 for p in parities) and all(50 <= t <= 76 for t in tones):
            guesses = [(1, True)]
        elif all(parities[i] != parities[i + 1] for i in range(window - 1)):
            # family 2: odd bases, so even-indexed symbols (one bin up) are even; family 3 the other way round
            guesses = [g for g in ((2, parities[0] == 0), (3, parities[0] == 1))
                       if all((29 if g[0] == 2 else 22) <= t <= (98 if g[0] == 2 else 105) for t in tones)]
        else:
            guesses = []
        if not guesses:
            step += STEPS
            continue
        hit = None
        for family, first_even in guesses:
            key = (family, tuple(tones))
            if key in known:
                hit = known[key]
            elif searches < max_searches:
                searches += 1
                state, matched = window_state(tones, family, first_even)
                hit = known[key] = (family, first_even, state) if matched >= window - 1 else None
            if hit:
                break
        if not hit:
            step += STEPS * 4                                    # nothing here; do not spend a search on every symbol of it
            continue
        family, first_even, state = hit
        # Walk back to the first symbol the generator explains: that is where the codeword starts.
        count, first = FAMILIES[family]

        def symbol(st, index_even):
            r = Rnd().at(st)
            base = r.draw(count) * 14 + first
            return base + (1 if family != 1 and index_even else 0) + 2 * r.draw(7)

        start_step, start_state, start_even = step, state, first_even
        # The search allows one wrong symbol; if that was the first one (a lead-in
        # symbol ahead of the codeword), move forward to the first symbol that fits.
        for _ in range(3):
            if track.tone(start_step) == symbol(start_state, start_even):
                break
            r = Rnd().at(start_state); r.draw(count); r.draw(7)
            start_step, start_state, start_even = start_step + STEPS, r.state, not start_even
        while True:
            previous = step_back(start_state, 2)
            if track.tone(start_step - STEPS) != symbol(previous, not start_even):
                break
            start_step, start_state, start_even = start_step - STEPS, previous, not start_even
        if family != 1 and not start_even:
            step += STEPS                                         # a codeword starts on an even-numbered symbol
            continue
        rnd, length, matched = Rnd().at(start_state), 0, 0
        for i in range(31):
            base = rnd.draw(count) * 14 + first
            expect = base + (1 if family != 1 and i % 2 == 0 else 0) + 2 * rnd.draw(7)
            got = track.tone(start_step + STEPS * i)
            if got == expect:
                matched += 1
                length = i + 1
            elif i - length >= 3:
                break
        fmt = 0 if length >= 27 else 1 if 13 <= length <= 17 else None
        if fmt is not None:
            symbols = CONTROL_FORMATS[fmt][0]
            found.append((start_step, fmt, family, start_state, min(matched, symbols)))
            covered.append((start_step - STEPS, start_step + STEPS * symbols))
            step = start_step + STEPS * symbols
        else:
            step += STEPS
    return found


def solve_sessions(frames, say=None):
    """From the generator states behind observed control frames, the link seed of each session.

    A session's codewords are drawn as continuous streams that begin at reseeds
    with (link seed + a known constant). Stepping an observed codeword's state
    back by the draws of the codes before it, then undoing the reseed, gives a
    candidate link seed for every code it could be. A seed is accepted when the
    codebook it generates accounts for the most observed frames (see the caller).
    Returns candidate link seeds with the frames that voted for each, best supported first."""
    votes = {}
    shifted = []
    for index, (_, fmt, family, state, _) in enumerate(frames):
        later = Rnd().at(state); later.draw(2); later.draw(2)      # one symbol is two draws
        for alternative in (state, later.state, step_back(state, 2)):
            shifted.append((index, fmt, family, alternative))
    for index, fmt, family, state in shifted:
        per_code = 2 * CONTROL_FORMATS[fmt][0]
        for side, base in SIDE.items():
            off = fmt + base
            for code in range(1, 26):                              # the first stream: codes 1 to 25
                for x in reseed_arguments(step_back(state, per_code * (code - 1)), 513):
                    votes.setdefault(x - 10 - off, set()).add(index)
            for code in range(41, 47):
                for x in reseed_arguments(step_back(state, per_code * (code - 41)), 513):
                    votes.setdefault(x - 300 - off, set()).add(index)
            for code in range(51, 58):
                for x in reseed_arguments(step_back(state, per_code * (code - 51)), 513):
                    votes.setdefault(x - 1500 - off, set()).add(index)
        for first, (_, term, _) in CONNECT_REQUEST.items():       # a connect request is drawn straight after its reseed
            for x in reseed_arguments(state, 513):
                votes.setdefault(x - (fmt + SIDE["caller"]) - term, set()).add(index)
    # The same codeword heard twice is one piece of evidence, not two: any codeword at
    # all fits some seed, so a seed must account for two different codewords.
    alternatives = {}
    for index, fmt, family, state in shifted:
        alternatives.setdefault(index, set()).add((fmt, state))
    word = {}
    for index in sorted(alternatives):
        word[index] = next((word[j] for j in word if alternatives[j] & alternatives[index]), index)
    return [(seed, supporters) for seed, supporters in sorted(votes.items(), key=lambda kv: -len(kv[1]))
            if len({word[i] for i in supporters}) >= 2 and 0 <= seed < (1 << 24)][:60]


def same_codeword(observed, codeword):
    """Equal, allowing the observed frame to have been cut one symbol early or late."""
    n = len(codeword)
    return observed == codeword or observed[1:] == codeword[:n - 1] or observed[:n - 1] == codeword[1:]


def explain_frames(frames, seed, session_family, callers):
    """Which observed single-tone frames a candidate session accounts for: {frame index: (side, code, caller)}."""
    labels = {}
    observed = {i: draw_codeword(Rnd().at(state), fmt, family) for i, (_, fmt, family, state, _) in enumerate(frames)}
    for side in SIDE:
        books = [(None, session_book(seed, side, session_family))]
        for value, call in callers.items():
            extra = session_book(seed, side, session_family, connect_seed=value)
            books.append((call, {k: v for k, v in extra.items() if k[1] in (49, 50)}))
        for caller, book in books:
            for (fmt, code), codeword in book.items():
                for i, (_, f, family, _, _) in enumerate(frames):
                    if f == fmt and same_codeword(observed[i], codeword) and family == (session_family if code in (49, 50) else code_family(code, session_family)):
                        labels[i] = (side, code, caller)
    return labels


def find_two_tone(track, strong_wide, crowd, seed, session_family, offset, callers, busy, keep=None):
    """Looks for every format-2 codeword of a session in the recording. Returns [(step, side, code, caller, tones matched)].
    With `keep` (a dict), the codeword each hit was matched against and the tuning offset used are put in it by step."""
    seconds = (2048 // STEPS) / 48000.0
    hits, words = [], {}
    for side in SIDE:
        books = [(None, session_book(seed, side, session_family))]
        for value, call in callers.items():
            extra = session_book(seed, side, session_family, connect_seed=value)
            books.append((call, {k: v for k, v in extra.items() if k[1] in (49, 50)}))
        for caller, book in books:
            for (fmt, code), codeword in book.items():
                if fmt != 2:
                    continue
                span = strong_wide.shape[0] - STEPS * len(codeword)
                if span <= 0:
                    continue
                score = np.zeros(span, np.int16)
                rows_busy = np.zeros(span, np.int32)
                for i, tones in enumerate(codeword):
                    for bin_ in tones:
                        col = bin_ * OVERSAMPLE - track.lo + offset
                        if 0 <= col < strong_wide.shape[1]:
                            score += strong_wide[STEPS * i:STEPS * i + span, col]
                    rows_busy += crowd[STEPS * i:STEPS * i + span]
                for start in np.nonzero((score >= 2 * len(codeword) - 1) & (rows_busy <= 26 * len(codeword)))[0]:
                    hits.append((int(score[start]), int(start), side, code, caller))
                    words[(int(start), side, code, caller)] = codeword
    out, taken = [], []
    for score, start, side, code, caller in sorted(hits, reverse=True):
        when = start * seconds
        if any(abs(start - t) < STEPS * 5 for t in taken) or any(lo - 0.1 < when < hi for lo, hi in busy):
            continue
        taken.append(start)
        out.append((start, side, code, caller, score))
        if keep is not None:
            keep[start] = (words[(start, side, code, caller)], offset)
    return out


MORSE = {".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H", "..": "I", ".---": "J",
         "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T",
         "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y", "--..": "Z", "-----": "0", ".----": "1", "..---": "2",
         "...--": "3", "....-": "4", ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9", "-..-.": "/"}


def keyed_tone(x):
    """What is sent as a plain 1500 Hz tone: the Morse identification at the end of a session
    (20 words per minute) and the tuning tone (about three seconds, unkeyed).
    Returns [(seconds, kind, text)] with kind "morse" or "tuning"."""
    n = np.arange(len(x))
    base = signal.resample_poly(x * np.exp(-2j * np.pi * 1500.0 * n / 48000.0), 1, 48)       # 1000 Hz, complex
    level = np.abs(signal.oaconvolve(base, np.ones(12) / 12, "same"))                        # about +-40 Hz wide
    passband = signal.sosfiltfilt(signal.butter(6, [300, 2900], "bandpass", fs=48000, output="sos"), x.astype(np.float64))
    power = np.clip(signal.resample_poly(passband ** 2, 1, 48), 0, None)                     # everything in the passband
    wide = np.sqrt(signal.oaconvolve(power, np.ones(12) / 12, "same").clip(0)) + 1e-12
    floor = np.percentile(level, 10) + 1e-12
    # On: clearly above the floor, and most of what is in the passband at that moment is this tone
    # (a lone tone of amplitude A gives level A/2 against a passband figure of 0.71 A).
    on = (level > 6.0 * floor) & (level > 0.4 * wide)
    edges = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    out, i = [], 0
    while i < len(starts):
        length = ends[i] - starts[i]
        if 2500 <= length <= 3600:
            out.append((starts[i] / 1000.0, "tuning", f"{length / 1000.0:.1f} s"))
            i += 1
            continue
        if not 35 <= length <= 230:
            i += 1
            continue
        j = i
        while j + 1 < len(starts) and starts[j + 1] - ends[j] < 520 and 35 <= ends[j + 1] - starts[j + 1] <= 230:
            j += 1
        marks = [(int(starts[k]), int(ends[k] - starts[k])) for k in range(i, j + 1)]
        if len(marks) >= 8:
            lengths = np.array([m[1] for m in marks])
            dot = float(np.median(lengths[lengths < 1.7 * lengths.min()]))                    # the short marks
            text, symbol = "", ""
            for k, (at, long_) in enumerate(marks):
                symbol += "-" if long_ > 2.0 * dot else "."
                gap = marks[k + 1][0] - (at + long_) if k + 1 < len(marks) else 10 * dot
                if gap > 2.0 * dot:
                    text += MORSE.get(symbol, "?")
                    symbol = ""
                    if gap > 5.0 * dot and k + 1 < len(marks):
                        text += " "
            if text.count("?") <= len(text) // 4 and 45 <= dot <= 80:
                # Clean keying has marks of one or three dot lengths and nothing in between.
                tidy = np.mean((np.abs(lengths - dot) < 0.4 * dot) | (np.abs(lengths - 3 * dot) < 0.7 * dot))
                if tidy < 0.95 or "?" in text:
                    text += "  (uncertain: the keying was not received cleanly)"
                out.append((marks[0][0] / 1000.0, "morse", text))
        i = j + 1
    return out


def unpack_callsign(payload):
    """Six bytes -> (callsign, bandwidth in Hz) as carried by the frame after a CQ."""
    bits = int.from_bytes(payload, "big")
    codes = [(bits >> (42 - 6 * i)) & 0x3F for i in range(8)]
    text = "".join(chr(64 + c) if 1 <= c <= 26 else chr(48 + c - 27) if 27 <= c <= 36 else "" for c in codes[:7])
    ssid, bandwidth = codes[7] & 15, {1: 500, 2: 2300, 3: 2750}.get(codes[7] >> 4)
    return text + (f"-{ssid}" if ssid else ""), bandwidth

# ------------------------------------------------------------------ main

DICTIONARY = None          # text-compression phrases, learned from lessons.flac and kept in phrases.bin; none are built in
RAW = False                # --raw: also print every frame's bytes and every control frame's tones as received


def load_dictionary(path):
    """Reads the text-compression phrase file: zlib-packed JSON, a list with one
    decoding tree per group, in the order of the three bits that open a compressed payload.
    A branch is [after a 0 bit, after a 1 bit]; a leaf is [phrase, next group],
    where the phrase is null for a code that only changes group and next group 0
    means stay."""
    import json
    import zlib
    states = {}

    def walk(node, code, codes):
        if node is None:
            return
        if len(node) == 2 and isinstance(node[1], int):
            codes[code] = (None if node[0] is None else node[0].encode("latin-1"), node[1])
        else:
            walk(node[0], code + "0", codes)
            walk(node[1], code + "1", codes)

    for number, group in enumerate(json.loads(zlib.decompress(open(path, "rb").read())), 1):
        states[number] = {"start": format(number - 1, "03b"), "codes": {}}
        walk(group, "", states[number]["codes"])
    by_start = {v["start"]: k for k, v in states.items() if k <= 8}
    return states, by_start


def decompress(payload):
    """Expands a text-compressed payload. Returns (text, whether all of it was read),
    or None when no phrase list is loaded or the payload does not start as one should."""
    if DICTIONARY is None or not payload or not any(v["codes"] for v in DICTIONARY[0].values()):
        return None
    states, by_start = DICTIONARY
    bits = bin(int.from_bytes(payload, "big"))[2:].zfill(8 * len(payload))
    bits = bits.rstrip(bits[-1])                                    # the padding is a run of equal bits
    if len(bits) < 3 or bits[:3] not in by_start:
        return None
    state, at, out = by_start[bits[:3]], 3, bytearray()
    longest = max(len(c) for v in states.values() for c in v["codes"])
    while at < len(bits):
        for width in range(1, longest + 1):
            hit = states[state]["codes"].get(bits[at:at + width])
            if hit is not None and at + width <= len(bits):
                phrase, nxt = hit
                if phrase is not None:
                    out += phrase
                if nxt:
                    state = nxt
                at += width
                break
        else:
            return bytes(out), False                # a code the phrase list does not have
    return bytes(out), True


# ------------------------------------------------------------------ unconnected broadcasts (KISS)

class _Bits:
    """The body of a broadcast object, read most significant bit first."""

    def __init__(self, body):
        self.bits = bin(int.from_bytes(body, "big"))[2:].zfill(8 * len(body)) if body else ""
        self.at, self.end = 0, len(self.bits)

    def take(self, width):
        if width > self.end - self.at:
            raise ValueError("ran out of bits")
        value = int(self.bits[self.at:self.at + width], 2)
        self.at += width
        return value

    def strip_padding(self):
        """Removes the trailing run of equal bits that fills the last byte."""
        if self.end:
            self.end = len(self.bits[:self.end].rstrip(self.bits[self.end - 1]))


def _address(b, width):
    """One compact address of a broadcast object."""
    first = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!:#$%&'()*+,-./;"
    general = first[:37]
    c = first[b.take(6)]                                   # IndexError on a code past the list: not an address
    if c in "!:#$%":
        root = {"!": "WIDE", ":": "PNW", "#": "MW", "$": "OR", "%": "WA"}[c]
        digit, suffix = b.take(1) + 1, b.take(1)
        if c == "!":
            suffix = suffix * 10 + b.take(1)
        return f"{root}{digit}-{suffix}" if suffix else f"{root}{digit}"
    if c == "&":
        return "ALL"
    if c == "'":
        return "CQ"
    if c in "()*":
        width_, base, root = {"(": (4, 20, "APIN"), ")": (3, 11, "APWW"), "*": (5, 16, "APDR")}[c]
        return f"{root}{b.take(width_) + base:02d}"
    if c in "+,-./":
        return ("APBPQ1", "APJYC1", "APOPYT", "APU25N", "APVARA")["+,-./".index(c)]
    out = "AP" if c == ";" else c
    while len(out) < width:
        g = general[b.take(6)]
        if g == " ":
            break
        out += g
    if c == ";":
        return out
    ssid = b.take(4)
    return f"{out}-{ssid}" if ssid else out


def _text(b, kind):
    """Seven-bit text, in which codes below 10 stand for whole words."""
    words = ("", "/A=00", "VARA", "PinPoint", "HF ", "ack", "APRS", "ping{", "Digi", "Gate")
    out = ""
    while b.end - b.at >= 7:
        v = b.take(7)
        if v >= 32:
            out += chr(v)
        elif v < len(words):
            out += words[v]
            if v == 1 and kind in (2, 3):
                out += f"{b.take(14):04d}"[:4]              # an altitude follows
    return out


def _special(b, kind, width):
    """APRS position (kinds 2 and 3), message (kind 4), then text."""
    out = ""
    if kind in (2, 3):
        out = "!" if kind == 2 else "@" + f"{b.take(20):06d}"[:6] + "h"
        lat = f"{b.take(20):06d}"[:6]
        out += lat[:4] + "." + lat[4:] + ("N" if b.take(1) else "S")
        out += "/\\IRVTDS"[b.take(3)] if b.take(1) else chr(b.take(7))
        lon = f"{b.take(21):07d}"[:7]
        out += lon[:5] + "." + lon[5:] + ("W" if b.take(1) else "E") + chr(b.take(7))
    elif kind == 4:
        out = ":" + _address(b, width).ljust(9) + ":"
    return out + _text(b, kind)


def unpack_broadcast(obj, command):
    """A complete broadcast object -> (who it is from, who to, by way of, its text), or None if it does
    not read as one. Command 2 is a raw payload with no addresses."""
    try:
        b = _Bits(obj[1:])
        if command == 2:
            if obj[0] & 1:
                b.strip_padding()
                return None, None, [], "".join(chr(b.take(7)) for _ in range((b.end - b.at) // 7))
            return None, None, [], obj[1:].decode("latin-1")
        width = 7 if command == 1 else 6
        count = (obj[0] & 7) + 1 if obj[0] & 8 else 0
        repeated = [bool(b.take(1)) for _ in range(count)]
        to, source = _address(b, width), _address(b, width)
        ap = to.startswith("AP")
        if count and ap and b.take(1):
            region = b.take(3)
            if not region:
                return None
            via = [f"{('WIDE', 'PNW', 'MW', 'OR', 'WA', '', '')[region - 1]}{i + 1}-1" for i in range(count)]
        else:
            via = [_address(b, width) for _ in range(count)]
        via = [name + ("*" if done else "") for name, done in zip(via, repeated)]
        kind = b.take(3 if ap else 1)
        if kind == 5:
            return None
        if kind == 6:                                       # third party
            text = "}" + _address(b, width) + ">" + _address(b, width) + ",TCPIP," + _address(b, width) + "*:"
            k = b.take(2)
            return source, to, via, text + _special(b, 0 if k == 3 else k + 2, width)
        if kind in (2, 3, 4):
            return source, to, via, _special(b, kind, width)
        if kind in (0, 7):
            b.strip_padding()
            return source, to, via, "".join(chr(b.take(7)) for _ in range((b.end - b.at) // 7))
        return source, to, via, "".join(chr(b.take(8)) for _ in range((b.end - b.at) // 8))
    except (ValueError, IndexError):
        return None


def _callsign_like(name):
    return bool(re.fullmatch(r"[A-Z0-9]{1,3}[0-9][A-Z0-9]{0,3}[A-Z](-\d{1,2})?", name or ""))


def describe_broadcast(source, to, via, text):
    """One line for a broadcast, or None when it does not look like one (a frame of ordinary
    traffic read as a broadcast gives nonsense, and is left alone)."""
    readable = sum(32 <= ord(c) < 127 for c in text) >= 0.9 * max(1, len(text))
    if source is None:
        # A chat program's fixed 20-character records: kind, two characters, locator, callsign, four more.
        record = re.fullmatch(r"([12])(..)([A-R]{2}[0-9]{2}[A-Xa-x ]{2})(.{7})(.{4})", text)
        if record and _callsign_like(record.group(4).strip()):
            kind, tag, grid, call, extra = record.groups()
            about = (f", slot {tag.strip()}" if tag.strip() else "") if kind == "1" else "".join(f", {w}" for w in beacon_tag(tag))
            return f"{'CQ' if kind == '1' else 'beacon'} from {call.strip()} in {grid.strip()}{about}" + (f" [{extra.strip()}]" if extra.strip() else "")
        return f"broadcast: {text.rstrip()}" if readable and len(text.strip()) >= 4 and any(c.isalpha() for c in text) else None
    if not (readable and _callsign_like(source.rstrip("*"))):
        return None
    return f"{source} to {to}" + (f" via {','.join(via)}" if via else "") + f": {text.rstrip()}"


def read_broadcasts(events):
    """Adds to each 500 Hz level 1, 2 or 4 data frame that is a block of a broadcast what the broadcast says.
    An object of several blocks is put together and checked; its text goes on the last block's line."""
    held, nibble, last_command, out = None, 0, 2, []
    for when, kind, key, text in events:
        if kind == "control":
            held = None                                     # an announcement starts a new object
        if kind != "data" or key[0] != 500 or key[1] not in (1, 2, 4) or len(key) < 4:
            out.append((when, kind, key, text))
            continue
        frame = key[3]
        field = frame[:-3]
        block = field if frame[-3] & 1 else field[:max(0, field.rfind(b"\x14"))]
        note = None
        if block:
            if held is not None:
                held += block[1:]
                if not block[0] & 0x80:
                    obj = bytes([block[0]]) + bytes(held[1:])
                    held = None
                    if crc16(obj) >> 12 == nibble:
                        command = (obj[0] >> 4) & 3
                        command = last_command if command == 3 else command
                        got = unpack_broadcast(obj, command)
                        note = got and describe_broadcast(*got)
                        last_command = command
            elif block[0] & 0x80 and len(block) > 2:
                held, nibble = bytearray(block[:1] + block[2:]), block[1] >> 4
                note = "first block of a longer broadcast"
            else:
                command = (block[0] >> 4) & 3
                command = last_command if command == 3 else command
                got = unpack_broadcast(block, command)
                note = got and describe_broadcast(*got)
                if note:
                    last_command = command
        out.append((when, kind, key, with_note(text, f"; {note}") if note else text))
    return out


def files_in(stream):
    """Files carried in a transmission's data, as chat programs send them: a header
    <SF:name.VarAC_gzip|size|MD5>, then <SFB> and the whole gzipped file in base64.
    Returns [(name, contents or None, note)]: contents only when every byte arrived,
    which the MD5 in the header proves."""
    import base64
    import gzip
    import hashlib
    text, out = stream.decode("latin-1"), []
    for header in re.finditer(r"<SF:([^|<>]{1,255})\|(\d{1,9})\|([0-9A-Fa-f]{32})>", text):
        name, size, md5 = header.group(1), int(header.group(2)), header.group(3).upper()
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', "", name.replace("\\", "/").split("/")[-1]).strip(". ") or "file"
        if name.lower().endswith(".varac_gzip"):
            name = name[:-11] or "file"
        rest = text[header.end():]
        body = re.search(r"(?:(\d{1,8}) )?<SFB>", rest)
        if not body:
            out.append((name, None, "its header was heard, but not the file itself"))
            continue
        # The file is one message; the number in front of it says how long, so the next message is not taken for part of it.
        packed = rest[body.end():body.end() + int(body.group(1)) - 5] if body.group(1) else re.match(r"[A-Za-z0-9+/=\s]*", rest[body.end():]).group(0)
        packed = re.sub(r"\s+", "", packed)
        try:
            raw = base64.b64decode(packed + "=" * (-len(packed) % 4))
        except ValueError:
            raw = b""
        if hashlib.md5(raw).hexdigest().upper() != md5:
            out.append((name, None, f"incomplete: {len(raw)} of {size} bytes arrived, so the checksum does not match"))
            continue
        try:
            out.append((name, gzip.decompress(raw), "complete, checksum matches"))
        except (OSError, EOFError):
            out.append((name, None, "the checksum matches but it does not unpack"))
    return out


def beacon_tag(tag):
    """What the two characters in a chat program's beacon say about the station."""
    tag = (tag or "").upper().ljust(2)
    bits = ord(tag[1]) - 65 if "A" <= tag[1] <= "P" else 0
    rank = int(tag[0]) if tag[0] in "0123" else ord(tag[0]) - 65 if tag[0] in "ABCD" else 0
    words = [w for on, w in ((bits & 1, "EmComm"), (bits & 2, "email gateway"), (bits & 4, "AI gateway"), (bits & 8, "BBS"),
                             (tag[0] in "ABCDZ", "scanning bands")) if on]
    return words + ([("", "Master", "Elite", "Elite and EmComm Specialist")[rank]] if rank else [])


def chat_messages(stream):
    """The messages in a connected transmission's data, as chat programs frame them:
    each is "<length> <text>". Returns the texts; data not framed that way comes back
    as one piece."""
    text, out, at = stream.decode("latin-1"), [], 0
    while at < len(text):
        head = re.match(r"(\d{1,8}) ", text[at:at + 10])
        if not head:
            break
        size = int(head.group(1))
        out.append(text[at + head.end():at + head.end() + size])
        at += head.end() + size
    if at < len(text) and text[at:].strip():
        out.append(text[at:])                                  # not framed, or the framing was lost
    return out


_CHAT_TAGS = {"Q": "asks to move off the calling frequency", "QSYR": "accepted the move", "QSYJ": "declined the move", "QJO": "declined the move",
              "TL": "has moved; talk now", "QSYU": "asks to move up 750 Hz", "QSYD": "asks to move down 750 Hz", "SR": "asks for a signal report",
              "SNRR": "asks for a signal report", "VER": "asks for the software version", "INFO": "asks for station info",
              "INFOJ": "declined to send info", "SQ": "asks which services are offered", "IE": "is idle and will disconnect",
              "AE": "is away and will disconnect", "AWAY": "is away", "AWQ": "is away", "DISC": "will disconnect", "VW": "has mail waiting",
              "SFRD": "is ready for the file", "SFAB": "stopped the file transfer", "BL": "file list"}
_CHAT_VALUES = {"S": "services: {}", "FC": "full callsign {}", "NAME": "name {}", "QTH": "location {}", "LOC": "locator {}"}


def read_chat(message):
    """One chat message as (what its control tags mean, the text that is left)."""
    notes = ["is typing"] if "&IT&" in message else []
    text = re.sub(r"&L[^&\s]*&?", "", message.replace("&IT&", ""))

    def tag(match):
        if match.group("file"):
            name, size, _ = match.group("file").split("|")
            notes.append(f"sends a file: {name.removesuffix('.VarAC_gzip')}, {size} bytes packed")
        elif match.group("body") is not None:
            notes.append(f"file contents ({len(match.group('body'))} characters)")
        elif match.group("freq"):
            notes.append(f"asks to move to {int(match.group('freq')) / 1e6:.4f} MHz")
        elif match.group("report"):
            notes.append(f"signal report {match.group('report')} dB")
        else:
            name, value = match.group("name"), match.group("value")
            notes.append(_CHAT_VALUES[name].format(value or "none") if name in _CHAT_VALUES else
                         _CHAT_TAGS.get(name, f"<{name}{':' + value if value else ''}>") + (f": {value}" if value and name == "BL" else ""))
        return ""

    text = re.sub(r"<SF:(?P<file>[^<>|]+\|\d+\|[0-9A-Fa-f]{32})>|<SFB>(?P<body>[A-Za-z0-9+/=\s]*)|<QSYF>(?P<freq>\d+)</QSYF>|<R(?P<report>[+-]?\d{1,2})>"
                  r"|<(?P<name>[A-Z]{1,6})(?::(?P<value>[^>]*))?>", tag, text)
    return notes, text.strip()


def transmissions(events):
    """Groups what was decoded into connected transmissions and broadcasts.
    Returns ([{start, caller, frames, data}], [(seconds, text)]).

    A transmission is a run of connected data frames: their payloads in order, compressed
    text expanded, exact repeats dropped. It ends at a connection header, at a gap of more
    than 30 seconds, or at the end. A frame that was not received leaves no trace, so the
    data is what was heard and may have holes; frames from both stations of a session, if
    both were heard, are in the order they were sent."""
    runs, current, last_end, last_payload, broadcasts = [], None, None, None, []
    acknowledged = refused = False                         # an ACK, or a NACK, was heard since the last data frame
    for when, kind, key, text in events:
        first = text.split("\n")[0]
        if kind == "control" and re.search(r"control frame  ACK\b", first):
            acknowledged = True
        if kind == "control" and re.search(r"control frame  NACK\b", first):
            refused = True
        if kind != "data" or len(key) < 4:
            continue
        said = re.search(r"; ((?:CQ|beacon) from .*|\S+ to \S+.*: .*|broadcast: .*)$", re.sub(r"  \[[^\]]+\]", "", first))
        if said:
            broadcasts.append((when, said.group(1)))
            continue
        if "first block of a longer broadcast" in first:
            continue
        frame = key[3]
        control, field = frame[-3], frame[:-3]
        payload = field[:len(field) - (1 if control & 2 else 0)]
        if not control & 1:
            payload = payload[:max(0, payload.rfind(b"\x14"))]
        header = re.search(r"connection header from (\S+?),", first)
        if header or current is None or when - last_end > 30.0:
            current = {"start": when, "frames": 0, "data": bytearray(), "caller": header.group(1) if header else "", "unsure": []}
            runs.append(current)
            last_payload = None
        # Frames carry no number. A frame is sent again only in a later turn, after the other
        # station did not acknowledge it. So the same bytes straight after, or after an
        # acknowledgement, are new data; after a refusal they are a repeat. After a pause in
        # which neither was heard it cannot be told: the frame is left out, and remembered
        # as one that may belong in, so that a file's checksum can settle it.
        same = payload == last_payload and last_end is not None and when - last_end > 1.0 and not acknowledged
        unsure = same and not refused
        last_end, acknowledged, refused = when + key[2], False, False
        if header or not payload:
            continue
        whole = decompress(payload) if control & 0x20 else None
        piece = whole[0] if whole and whole[1] else payload
        if same:
            if unsure:
                current["unsure"].append((len(current["data"]), bytes(piece)))
            continue
        last_payload = payload
        current["data"] += piece
        current["frames"] += 1
    return [r for r in runs if r["data"]], broadcasts


def conversation(run, limit=400):
    """A transmission's data as lines to read: chat messages with what their tags mean, or the text itself."""
    lines = []
    for message in chat_messages(bytes(run["data"])):
        notes, text = read_chat(message)
        shown = "".join(c if 32 <= ord(c) < 127 or c in "\r\n" else "." for c in text).replace("\r\n", " / ").replace("\r", " / ").replace("\n", " / ")
        for note in notes:
            lines.append(("note", note))
        if shown:
            lines.append(("text", shown[:limit] + ("…" if len(shown) > limit else "")))
    return lines


def readings(run, limit=1024):
    """Every way a transmission's data may read: as put together, then with each
    combination of the frames that may or may not have been repeats put back in."""
    from itertools import combinations
    yield bytes(run["data"])
    unsure, tried = run.get("unsure", []), 1
    for count in range(1, len(unsure) + 1):
        for chosen in combinations(range(len(unsure)), count):
            if tried >= limit:
                return
            data = bytearray(run["data"])
            for i in sorted(chosen, reverse=True):            # from the end, so earlier places stay right
                data[unsure[i][0]:unsure[i][0]] = unsure[i][1]
            tried += 1
            yield bytes(data)


def save_transmissions(events, folder, name):
    """Writes what was received to files in `folder`: each connected transmission's data as
    one file, each file sent inside one (when all of it arrived), and the broadcasts as a
    text file. Returns [(path, what it is)]."""
    import os
    os.makedirs(folder, exist_ok=True)
    stem = os.path.splitext(os.path.basename(name))[0]
    runs, heard = transmissions(events)
    broadcasts = [f"{when:9.2f} s  {text}" for when, text in heard]
    saved = []
    for run in runs:
        who = f"-{run['caller']}" if run["caller"] else ""
        path = os.path.join(folder, f"{stem}-{int(run['start']):05d}s{who}.bin")
        with open(path, "wb") as out:
            out.write(run["data"])
        doubt = len(run["unsure"])
        saved.append((path, f"{len(run['data'])} bytes from {run['frames']} data frame(s)" + (
            f"; {doubt} more frame(s) carried the same bytes as the one before with no acknowledgement heard between:"
            " taken as repeats and left out, which cannot be told from the signal" if doubt else "")))
        # A file's checksum settles what the signal cannot: the reading in which it matches is the right one.
        found = {}
        for data in readings(run):
            for sent_as, contents, note in files_in(data):
                if contents is not None or sent_as not in found:
                    found[sent_as] = (contents, note)
            if found and all(c is not None for c, _ in found.values()):
                break
        for sent_as, (contents, note) in found.items():
            if contents is None:
                saved.append((f"(file {sent_as})", note))
                continue
            target, n = os.path.join(folder, sent_as), 1
            while os.path.exists(target):                       # never over an existing file
                n += 1
                root, ext = os.path.splitext(sent_as)
                target = os.path.join(folder, f"{root} ({n}){ext}")
            with open(target, "wb") as out:
                out.write(contents)
            saved.append((target, f"file sent in that transmission: {len(contents)} bytes, {note}"))
    if broadcasts:
        path = os.path.join(folder, f"{stem}-broadcasts.txt")
        with open(path, "w") as out:
            out.write("\n".join(broadcasts) + "\n")
        saved.append((path, f"{len(broadcasts)} broadcast(s)"))
    return saved


def control_span(text):
    """Seconds a control frame lasts, from the format its line names (31, 15 or 7 symbols)."""
    fmt = re.search(r"format (\d)", text)
    return CONTROL_FORMATS[int(fmt.group(1)) if fmt else 0][0] * 2048 / 48000.0


def with_note(text, note):
    """Adds a note to the first line of an event's text, before any detail lines."""
    first, sep, rest = text.partition("\n")
    return first + note + sep + rest


def describe(frame, show):
    """One line about a data frame; with show, its payload as hex and as text."""
    control = frame[-3]
    field = frame[:-3]
    full, has_next, compressed = control & 1, (control >> 1) & 1, (control >> 5) & 1
    text = f"{len(frame)} bytes, checksum valid; control 0x{control:02x}" + (" compressed" if compressed else "") + (" full" if full else "")
    limit = len(field) - (1 if has_next else 0)
    payload = field[:limit]
    if not full:
        end = payload.rfind(b"\x14")
        payload = payload[:end] if end >= 0 else b""
    # The first data frame of a connection is a header: the caller's packed
    # callsign, a zero byte and a flags byte whose top bit is always set.
    if len(payload) == 8 and has_next and not compressed and payload[6] == 0 and payload[7] & 0x80:
        bits = int.from_bytes(payload[:6], "big")
        codes = [(bits >> (42 - 6 * i)) & 0x3F for i in range(8)]
        call = "".join(chr(64 + c) if 1 <= c <= 26 else chr(48 + c - 27) if 27 <= c <= 36 else "" for c in codes[:7])
        ssid = codes[7] & 0x1F
        call += {0: "", 16: "-T", 17: "-R", 18: "-X", 19: "-L"}.get(ssid, f"-{ssid}")
        flags = payload[7]
        compression = {0: "off", 1: "text", 2: "files"}.get((flags >> 1) & 3, "unknown")
        text += (f"; connection header from {call}, offering level {field[-1]}; "
                 f"{'registered' if flags & 1 else 'not registered'}, compression {compression}"
                 + (f", encryption setting {(flags >> 4) & 3}" if (flags >> 4) & 3 else ""))
    if RAW:
        text += f"\n        raw frame ({len(frame)} bytes): {frame.hex()}"
    if not show:
        return text
    printable = "".join(chr(c) if 0x20 <= c < 0x7f else "." for c in payload)
    text += f"\n        payload {len(payload)} bytes" + (" (text-compressed, shown as sent)" if compressed else "") + f": {payload.hex()}\n        as text: {printable}"
    if compressed:
        expanded = decompress(payload)
        if expanded is not None:
            expanded, whole = expanded
            text += (f"\n        expanded to {len(expanded)} bytes: " if whole else
                     f"\n        ONLY PARTLY EXPANDED (the phrase list lacks a code met after {len(expanded)} bytes): ") + "".join(chr(c) if 0x20 <= c < 0x7f else "\\r" if c == 13 else "\\n" if c == 10 else "." for c in expanded)
        elif DICTIONARY is None:
            text += "\n        (no phrase list: run learn_phrases.py to learn it from lessons.flac)"
    if has_next:
        text += f"\n        next level offered: {field[-1]}"
    return text


PAD_SECONDS = 5.5          # silence put before and after the audio so that frames cut off by its edges can still be placed
_cache = {}


def decode_all(x, a, table_state, white_state):
    """Everything the decoder can find in one stretch of audio. Returns events
    (seconds from the start of x, kind, key, text), sorted by time. A frame
    whose start lies before the audio, or whose end lies after it, is still
    looked for: the code spreads every packet over the whole frame, so a
    frame with part missing can decode from the rest."""
    wanted = [int(v) for v in a.levels.split(",")]
    # Stages, for reporting progress: one per level looked for, then callsign frames, control frames and the tone.
    done = 0
    total = sum(1 for b in (int(v) for v in a.bw.split(",")) for n in range(1, LADDER.get(b, 0) + 1) if n in wanted) + (4 if a.control else 0)
    _TONES.clear()
    pad = int(PAD_SECONDS * 48000)
    length = len(x)
    x = np.concatenate([np.zeros(pad, np.float32), x, np.zeros(pad, np.float32)])
    events = []
    bandwidths = [int(v) for v in a.bw.split(",")]
    tables = {}
    for bandwidth in bandwidths:
        usable_levels = [n for n, row in enumerate(ROWS[bandwidth][:LADDER[bandwidth]], 1)
                         if n in wanted]
        if not usable_levels:
            continue
        tables[bandwidth] = build_levels(max(usable_levels), table_state, bandwidth)
    levels = build_levels(15, table_state) if a.control else tables.get(500, {})
    lengths = [lv.k for t in tables.values() for lv in t.values()] + [lv.k for lv in levels.values() if lv.kind == "fsk"]
    if not lengths:
        return []                                   # nothing was asked for that these bandwidths have
    longest = max(lengths)
    white = whitening(longest, white_state)
    spectrum = phasors = None
    for bandwidth, table in tables.items():
        for v, level in table.items():
            if level.kind != "psk" or v not in wanted:
                continue
            done += 1
            _step(done, total, f"{bandwidth} Hz level {v}, PSK")
            if spectrum is None:
                spectrum, phasors = Spectrum(x), psk_phasors(white_state)
            for when, offset, quality, frame in psk_receive(spectrum, level, phasors, white):
                span = (level.symbols - 1) * 32 / 3000.0
                events.append((when, "data", (bandwidth, v, span, frame), f"{bandwidth} Hz level {v}  offset {offset:+6.1f} Hz  sync {quality:.2f}  {describe(frame, a.show)}"))
    grids, ofdm_table = {}, None
    for bandwidth, table in tables.items():
        for v, level in table.items():
            if level.kind != "ofdm" or v not in wanted:
                continue
            done += 1
            _step(done, total, f"{bandwidth} Hz level {v}, OFDM")
            if ofdm_table is None:
                ofdm_table = ofdm_phasors(white_state)
            for when, offset, quality, frame, how in ofdm_receive(grids, x, level, ofdm_table, white, a.receiver):
                span = (level.symbols - 1) * 1152 / 48000.0
                events.append((when, "data", (bandwidth, v, span, frame), with_note(f"{bandwidth} Hz level {v}  offset {offset:+6.1f} Hz  sync {quality:.2f}  {describe(frame, a.show)}", "" if how == "plain" else f"  [{how}]")))
    grids.clear()
    for bandwidth, table in tables.items():
        for v, level in table.items():
            if level.kind != "fsk" or v not in wanted:
                continue
            done += 1
            _step(done, total, f"{bandwidth} Hz level {v}, tone-shift")
            for when, offset, hits, frame in find_and_decode(x, level, white):
                span = (level.symbols - 1) * 16 * level.sps / 48000.0
                events.append((when, "data", (bandwidth, v, span, frame), f"{bandwidth} Hz level {v}  offset {offset:+6.1f} Hz  pilots {hits}/24  {describe(frame, a.show)}"))
    if a.control:
        _step(done + 1, total, "callsign frames")
        # The frame that follows a CQ: row 15 of the table, the caller's callsign.
        for when, offset, hits, frame in find_and_decode(x, levels[15], white, accept_clean=True):
            verified = not frame.startswith(b"UNVERIFIED")
            frame = frame if verified else frame[len(b"UNVERIFIED"):]
            call, bandwidth = unpack_callsign(frame[:6])
            status = "checksum valid" if verified else "received exactly as sent, but its checksum does not follow the usual rule"
            events.append((when, "callsign", (500, 15, 92 * 2048 / 48000.0), f"callsign frame  offset {offset:+6.1f} Hz  pilots {hits}/24  {status}: {call}, calling on {bandwidth} Hz"
                           + (f"\n        raw frame ({len(frame)} bytes): {frame.hex()}" if RAW else "")))
        import re
        # Tone-shift data frames are also single tones on the control grid: anything
        # that overlaps a frame already decoded is not a control frame.
        busy = [(w, w + v[2]) for w, _, v, _ in events]
        _step(done + 2, total, "control frames: searching 16.7 million states for each codeword")
        track = ControlTrack(x)
        seconds = (2048 // STEPS) / 48000.0
        frames = find_control_frames(track, busy)
        heard = {}
        for _, _, _, text in events:
            for call in re.findall(r"connection header from (\S+?),|: (\S+?), calling on", text):
                call = call[0] or call[1]
                heard[station_hash(call)] = call
        median = np.median(track.power, axis=1, keepdims=True)
        strong = track.power > np.maximum(6.0 * median, 0.25 * track.power.max(axis=1, keepdims=True))
        wide = strong.copy(); wide[:, 1:] |= strong[:, :-1]; wide[:, :-1] |= strong[:, 1:]
        crowd = strong.sum(1)
        # A session's key must account for its frames. Several keys can explain two or
        # three single-tone frames, so the candidates that explain the most of those are
        # then compared on how many two-tone frames of their codebooks are in the audio.
        named, two_tone, unexplained = {}, [], set(range(len(frames)))
        matched_pairs = {}                                    # two-tone frames: step -> (codeword matched, tuning offset)
        candidates = solve_sessions(frames)
        while True:
            ranked = []
            for seed, supporters in candidates:
                if len(supporters & unexplained) < 2:
                    continue
                for session_family in (1, 2, 3):
                    labels = {i: v for i, v in explain_frames(frames, seed, session_family, heard).items() if i in unexplained}
                    # The same frame sent again is not further evidence: count different codewords.
                    different = len({(frames[i][1], frames[i][3]) for i in labels})
                    if different >= 2:
                        ranked.append((different, seed, session_family, labels))
            if not ranked:
                break
            ranked.sort(key=lambda r: -r[0])
            best = None
            for count, seed, session_family, labels in ranked[:4]:
                offset = int(np.median([track.offset[frames[i][0]] for i in labels]))
                details = {}                                  # this candidate's own matches: only the winner's are kept
                hits = find_two_tone(track, wide, crowd, seed, session_family, offset, heard, busy, details)
                total = count + len(hits)
                if best is None or total > best[0]:
                    best = (total, seed, session_family, labels, hits, details)
            _, seed, session_family, labels, hits, details = best
            matched_pairs.update(details)
            for index, value in labels.items():
                named[index] = (seed,) + value
            two_tone += [(seed,) + h for h in hits]
            unexplained -= set(labels)
        # Heard from one side only, "the caller under key K" and "the answerer under key K - 228"
        # draw identical codewords (the two sides' offsets differ by 228). A connect reply is
        # only ever sent by the answerer, which settles it for a session that contains one.
        for seed in {v[0] for v in named.values()}:
            mine = {i: v for i, v in named.items() if v[0] == seed}
            replies = any(15 <= v[2] <= 18 or 22 <= v[2] <= 25 or 41 <= v[2] <= 44 for v in mine.values())
            if replies and all(v[1] == "caller" for v in mine.values()):
                for i, v in mine.items():
                    named[i] = (seed - 228, "answerer") + v[2:]
                two_tone = [(s - 228, start, "answerer", code, caller, score) if s == seed else (s, start, side, code, caller, score)
                            for s, start, side, code, caller, score in two_tone]
        # A frame no session explains may still be a connect request, which is drawn straight
        # from (called station's key + a constant): list the keys it would mean, and name the
        # station if one of them belongs to a callsign heard in this recording.
        requests = {}
        for index, (step, fmt, family, state, matched) in enumerate(frames):
            if index in named or fmt != 0:
                continue
            options = []
            for first, (bandwidth, term, request_family) in CONNECT_REQUEST.items():
                if request_family == family:
                    options += [(x - SIDE["caller"] - term, bandwidth) for x in reseed_arguments(state, 513) if 0 <= x - SIDE["caller"] - term < (1 << 24)]
            known = [(heard[k], bw) for k, bw in options if k in heard]
            repeats = sum(1 for other in frames if other[1] == fmt and other[3] == state)
            if known:
                requests[index] = f"CONNECT REQUEST {known[0][1]} Hz to {known[0][0]}"
            elif repeats >= 3 and options and not any(
                    kind in ("data", "callsign") and 0 < w - other[0] * seconds < 6.0
                    for other in frames if other[1] == fmt and other[3] == state for w, kind, _, _ in events):
                keys = ", ".join(f"0x{k:06x} ({bw} Hz)" for k, bw in options[:4])
                requests[index] = (f"sent {repeats} times with nothing else: consistent with a CONNECT REQUEST being repeated; "
                                   f"the called station's key would be {keys}")
        def raw_pairs(step):
            """For a two-tone frame: the two strongest tones received in each symbol, and the pairs of its codeword."""
            codeword, tuning = matched_pairs[step]
            grid = np.arange(20, 109)
            got = []
            for i in range(len(codeword)):
                row = track.power[min(step + STEPS * i, len(track.power) - 1)]
                level = row[np.clip(grid * OVERSAMPLE - track.lo + tuning, 0, len(row) - 1)]
                order = np.argsort(-level)
                # The second tone is the strongest one that is not the first tone's own skirt.
                second = next(int(k) for k in order[1:] if abs(int(k) - int(order[0])) > 1)
                got.append("+".join(str(int(b)) for b in sorted((grid[order[0]], grid[second]))))
            want = " ".join("+".join(str(b) for b in sorted(pair)) for pair in codeword)
            return (f"\n        tone pairs received (bins of 23.4375 Hz): {' '.join(got)}"
                    f"\n        tone pairs of the codeword it matches:    {want}")

        def received(step, symbols):
            """The strongest tone actually received in each symbol ('-' where none stood out)."""
            tones = [track.tone(step + STEPS * i) for i in range(symbols)]
            return " ".join(str(t) if t >= 0 else "-" for t in tones)

        def raw_tones(step, fmt, family, state):
            symbols = CONTROL_FORMATS[fmt][0]
            codeword = " ".join(str(t[0]) for t in draw_codeword(Rnd().at(state), fmt, family))
            return (f"\n        tones received (bins of 23.4375 Hz): {received(step, symbols)}"
                    f"\n        tones of the codeword it matches:    {codeword}"
                    f"\n        generator state at the codeword's start: 0x{state:06x}")

        for index, (step, fmt, family, state, matched) in enumerate(frames):
            symbols = CONTROL_FORMATS[fmt][0]
            if index in requests:
                events.append((step * seconds, "control", (state, True), f"control frame  {requests[index]}  (format {fmt}, {matched}/{symbols} tones)"
                               + (raw_tones(step, fmt, family, state) if RAW else "")))
                continue
            if index in named:
                seed, side, code, caller = named[index]
                callee = f", called station {heard[seed]}" if seed in heard else ""
                who = f"; caller {caller}" if caller else ""
                text = (f"control frame  {CODE_NAMES[code]}  (sent by the {side}; format {fmt}, {matched}/{symbols} tones; "
                        f"session key 0x{seed:06x}{callee}{who})")
            else:
                text = f"control frame  format {fmt}, tone set {family}, {matched}/{symbols} tones  codeword drawn from generator state 0x{state:06x}"
            if RAW:
                text += raw_tones(step, fmt, family, state)
            events.append((step * seconds, "control", (state, index in named), text))
        for seed, start, side, code, caller, score in two_tone:
            callee = f", called station {heard[seed]}" if seed in heard else ""
            who = f"; caller {caller}" if caller else ""
            events.append((start * seconds, "control", (seed, True), f"control frame  {CODE_NAMES[code]}  (sent by the {side}; format 2, {score}/14 tones; session key 0x{seed:06x}{callee}{who})"
                           + (raw_pairs(start) if RAW and start in matched_pairs else "")))
        _step(done + 4, total, "Morse identification and tuning tone")
        for when, kind, text in keyed_tone(x):
            if kind == "morse":
                events.append((when, "morse", (text, True), f"Morse identification at 1500 Hz: {text}"))
            else:
                events.append((when, "tuning", (text, True), f"tuning tone at 1500 Hz, {text}"))
        # A control frame that belongs to no solved session: its meaning is read from what follows it.
        events.sort(key=lambda e: e[0])
        meaning = {}
        for i, (when, kind, key, _) in enumerate(events):
            if kind != "control" or key[1]:
                continue
            for later, kind2, what, _ in events[i + 1:]:
                if later - when > 6.0:
                    break
                if kind2 in ("data", "callsign"):
                    meaning.setdefault(key[0], []).append("CQ (a callsign frame follows)" if kind2 == "callsign" else f"broadcast announcement, level {what[1]}")
                    break
        names = {key: max(set(v), key=v.count) for key, v in meaning.items()}
        def with_meaning(text, key):
            first, _, rest = text.partition("\n")              # the meaning belongs on the frame's own line
            return first + f"  = {names.get(key[0], 'meaning not established')}" + ("\n" + rest if rest else "")

        events = [(w, k, key, with_meaning(text, key) if k == "control" and not key[1] else text)
                  for w, k, key, text in events]
    events.sort(key=lambda e: e[0])
    events = read_broadcasts(events)
    out = []
    for when, kind, key, text in events:
        when -= PAD_SECONDS
        span = key[2] if kind in ("data", "callsign") else 0.3 if kind in ("morse", "tuning") else control_span(text)
        if when < -0.02:
            text = with_note(text, f"  [joined late: first {min(100, int(round(-when / span * 100)))}% of the frame not received]")
        elif when + span > length / 48000.0 + 0.02:
            text = with_note(text, f"  [cut short: last {min(100, int(round((when + span - length / 48000.0) / span * 100)))}% not received]")
        out.append((when, kind, key, text))
    return out


def main():
    p = argparse.ArgumentParser(description="Decode VARA HF data frames, CQ and control frames from a WAV file or a live audio stream. No tables or seeds are built in.")
    p.add_argument("recording", help="WAV file, or - for raw 48 kHz 16-bit mono audio on standard input (live)")
    p.add_argument("--levels", default="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17", help="levels to look for")
    p.add_argument("--bw", default="500,2300,2750", help="bandwidths to look for")
    p.add_argument("--seeds", help="TABLE,WHITENING generator states in hex, to skip learning them")
    p.add_argument("--receiver", default="loop", choices=["plain", "trellis", "loop"],
                   help="OFDM frames that plain demodulation cannot decode: give up (plain), retry with the trellis demodulator, or also let it exchange beliefs with the decoder (loop, default)")
    p.add_argument("--no-control", dest="control", action="store_false", help="skip control frames and CQ callsign frames")
    p.add_argument("--window", type=float, default=24.0, help="live: seconds of audio examined at a time")
    p.add_argument("--dictionary", help="text-compression phrase file to use (default: phrases.bin beside this script, learned from lessons.flac on the first run)")
    p.add_argument("--raw", action="store_true", help="also print every frame's bytes (control byte and checksum included) and every control frame's tones")
    p.add_argument("--show", action="store_true", default=True, help=argparse.SUPPRESS)       # kept so old command lines still work
    p.add_argument("--save", metavar="FOLDER", help="write what was received to files there: each connected transmission's data, and the broadcasts")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto",
                   help="color the output: auto (the default) colors it when writing to a terminal and NO_COLOR is not set")
    p.add_argument("--brief", dest="show", action="store_false", help="one line per frame, without its contents")
    a = p.parse_args()
    import os
    import sys
    global COLOR
    COLOR = a.color == "always" or (a.color == "auto" and sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    if COLOR:
        builtins.print(banner())
    # Say so now if the levels asked for do not exist at the bandwidths asked for,
    # before any time is spent on the audio.
    try:
        wanted = {int(v) for v in a.levels.split(",")}
        bandwidths = [int(v) for v in a.bw.split(",")]
    except ValueError:
        p.error("--levels and --bw take numbers separated by commas")
    unknown = [b for b in bandwidths if b not in LADDER]
    if unknown:
        p.error(f"--bw {unknown[0]}: the bandwidths are 500, 2300 and 2750")
    if not a.control and not any(1 <= v <= LADDER[b] for b in bandwidths for v in wanted):
        have = "; ".join(f"{b} Hz has levels 1 to {LADDER[b]}" for b in bandwidths)
        p.error(f"none of the levels {sorted(wanted)} exists at the chosen bandwidths ({have})")
    global DICTIONARY, RAW
    RAW = a.raw
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    beside = os.path.join(here, "phrases.bin")
    if not a.dictionary and not os.path.exists(beside) and os.path.exists(os.path.join(here, "lessons.flac")):
        # First run: the phrase list is learned from the lesson recording and kept.
        import learn_phrases
        if COLOR:                                    # one line that says so, then gets out of the way
            builtins.print(f"  {_AMBER}●{_RESET} {_DIM}first run: learning the text-compression phrases from lessons.flac{_RESET}", end="", flush=True)
            learn_phrases.build([os.path.join(here, "lessons.flac")], beside, lambda text: None)
            builtins.print("\r\033[K", end="", flush=True)
        else:
            print("first run: learning the text-compression phrases from lessons.flac")
            learn_phrases.build([os.path.join(here, "lessons.flac")], beside, lambda text: print("  " + text))
    if a.dictionary or os.path.exists(beside):
        DICTIONARY = load_dictionary(a.dictionary or beside)
    if a.recording == "-":
        if a.save:
            p.error("--save works on recordings: record the stream to a file and decode that")
        return live(a)
    x = read_wav(a.recording)
    if COLOR:
        return show(a, x, os.path.basename(a.recording))
    print(f"{a.recording}: {len(x) / 48000:.1f} s")
    if a.seeds:
        table_state, white_state = (int(v, 16) for v in a.seeds.split(","))
    else:
        print("learning the seeds from this recording:")
        learned = learn_seeds(x, print)
        if learned is None:
            raise SystemExit("the seeds could not be learned: this recording has no two readable tone-shift frames of one level")
        table_state, white_state = learned
        print(f"  -> table seed state 0x{table_state:06x} (seeding numbers that give it: {seeding_numbers(table_state)})")
        print(f"  -> whitening seed state 0x{white_state:06x} (seeding numbers that give it: {seeding_numbers(white_state)})")
    events = decode_all(x, a, table_state, white_state)
    for when, _, _, text in events:
        print(f"  t={when:8.3f} s  {text}")
    for run in transmissions(events)[0]:
        said = conversation(run)
        if said:
            print(f"  transmission at {run['start']:.1f} s" + (f", connection opened by {run['caller']}" if run["caller"] else "")
                  + f": {len(run['data'])} bytes in {run['frames']} data frame(s)")
            for kind, line in said:
                print(f"        {'(' + line + ')' if kind == 'note' else line}")
    for path, what in save_transmissions(events, a.save, a.recording) if a.save else []:
        print(f"  saved {path}: {what}")
    counts = {k: sum(1 for e in events if e[1] == k) for k in ("data", "callsign", "control", "morse", "tuning")}
    print(f"{counts['data']} data frame(s), {counts['callsign']} callsign frame(s), {counts['control']} control frame(s), "
          f"{counts['morse']} Morse identification(s), {counts['tuning']} tuning tone(s)")


class LiveDecoder:
    """Decodes a stream that arrives in pieces. Give it audio with feed() as it comes
    and it returns what it has found: [(seconds since the stream began, kind, text)].
    Kinds are those of decode_all, plus "seeds" when the seeds have just been learned
    and "behind" when a look took longer than the audio it covered.

    The last `window` seconds are examined every half window, so a frame is reported
    within about half a window of its end, and frames that straddle two looks are
    caught by the next one. Until the seeds are known, each look first tries to learn
    them from what has been heard so far. Audio may be at any sample rate."""

    def __init__(self, a, rate=48000, seeds=None):
        self.a, self.rate, self.seeds = a, int(rate), seeds
        self.window = int(a.window * self.rate)
        self.hop = max(1, self.window // 2)
        self.heard = np.zeros(0, np.float32)
        self.pending = np.zeros(0, np.float32)
        self.kept_from = 0                              # sample number of heard[0] since the stream began
        self.seen = {}
        self.backlog = False                            # set on the look where the seeds are first learned
        self.hold = min(7.0, a.window / 2)              # never longer than a look, or a held frame would leave the window unreported

    def _decode(self, piece, origin, hold):
        """Decodes one stretch and returns the events not returned before. While the
        stream is running, a control frame in the newest `hold` seconds waits for the
        next look, because what follows it (which gives it its meaning) may not be in
        yet. Everything else stands on its own and is returned at once."""
        length, out = len(piece) / self.rate, []
        for when, kind, key, text in decode_all(to_48k(piece, self.rate), self.a, *self.seeds):
            if kind == "control" and hold is not None and when > length - hold:
                continue
            absolute = origin / self.rate + when
            mark = (kind, round(absolute / 0.5), "" if kind == "control" else text.split("\n")[0].split("  [")[0][-40:])
            if any(m[0] == kind and abs(m[1] - mark[1]) <= 1 and m[2] == mark[2] for m in self.seen):
                continue
            self.seen[mark] = True
            out.append((absolute, kind, text))
        # Only marks near what can still be decoded are needed to spot a repeat.
        oldest = round((origin / self.rate - 2 * self.a.window) / 0.5)
        for mark in [m for m in self.seen if m[1] < oldest]:
            del self.seen[mark]
        return out

    def _learn(self, piece):
        learned = learn_seeds(to_48k(piece, self.rate), lambda *_: None)
        if not learned:
            return []
        self.seeds, self.backlog = learned, True
        now = (self.kept_from + len(self.heard)) / self.rate
        return [(now, "seeds", f"seeds learned from the air: table state 0x{learned[0]:06x}, whitening state 0x{learned[1]:06x}")]

    def _look(self, piece):
        import time
        self.heard = np.concatenate([self.heard, piece])
        out, window, hop = [], self.window, self.hop
        if self.seeds is None:
            if len(self.heard) >= 2 * hop:
                out += self._learn(self.heard[-min(len(self.heard), 12 * hop):])
            if self.seeds is None:
                dropped = max(0, len(self.heard) - 12 * hop)       # counted before the cut, so later times stay right
                self.kept_from += dropped
                self.heard = self.heard[dropped:]
                return out
        if len(self.heard) > window:
            if self.backlog:
                # Just after the seeds were learned, the audio kept while searching for
                # them is decoded window by window, once, so that nothing heard before
                # the seeds were known is lost. (In steady running the window that
                # starts at 0 here is the one the previous look already decoded.)
                for at in range(0, len(self.heard) - window, hop):
                    out += self._decode(self.heard[at:at + window], self.kept_from + at, self.hold)
                self.backlog = False
            self.kept_from += len(self.heard) - window
            self.heard = self.heard[-window:]
        started = time.time()
        out += self._decode(self.heard, self.kept_from, self.hold)
        took = time.time() - started
        if took > self.a.window / 2:
            out.append(((self.kept_from + len(self.heard)) / self.rate, "behind",
                        f"this look took {took:.1f} s for {self.a.window / 2:.0f} s of new audio: falling behind; narrow --bw or --levels"))
        return out

    def feed(self, samples):
        """More audio (float32, -1 to 1, at the rate given). Returns the events it led to."""
        self.pending = np.concatenate([self.pending, np.asarray(samples, np.float32)])
        out = []
        while len(self.pending) >= self.hop:
            out += self._look(self.pending[:self.hop])
            self.pending = self.pending[self.hop:]
        return out

    def finish(self):
        """The stream has ended: nothing more is coming, so what was being held back is returned now."""
        self.heard, self.pending = np.concatenate([self.heard, self.pending]), np.zeros(0, np.float32)
        out = []
        if self.seeds is None and len(self.heard):
            out += self._learn(self.heard)
        if self.seeds and len(self.heard):
            out += self._decode(self.heard, self.kept_from, None)
        return out


def live(a):
    """Decodes audio as it arrives on standard input (raw 48 kHz, 16-bit, mono)."""
    import sys
    import time
    seeds = tuple(int(v, 16) for v in a.seeds.split(",")) if a.seeds else None
    engine = LiveDecoder(a, 48000, seeds)
    began = time.time()

    def tell(events):
        for at, kind, text in events:
            if kind == "seeds":
                print(text, flush=True)
            elif kind == "behind":
                print(f"  ({text})", flush=True)
            else:
                print(f"  {time.strftime('%H:%M:%S', time.localtime(began + at))}  {text}", flush=True)

    print(f"listening: {a.window:.0f} s window, a look every {a.window / 2:.0f} s" + ("" if seeds else "; seeds not known yet, learning from the first frames heard"), flush=True)
    while True:
        raw = sys.stdin.buffer.read(engine.hop * 2)
        if not raw:
            break
        tell(engine.feed(np.frombuffer(raw[:len(raw) // 2 * 2], "<i2").astype(np.float32) / 32768.0))
    tell(engine.finish())


if __name__ == "__main__":
    main()
