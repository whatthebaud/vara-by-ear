#!/usr/bin/env python3
"""VARA HF decoder as a stream filter, for OpenWebRX+ and anything else that pipes audio.

    some-audio-source | python3 openwebrx/vara_owrx_stream.py --rate 12000 --text

Reads 16-bit signed little-endian mono audio (raw, or a WAV stream) on standard
input at any sample rate and writes one line per decoded event: JSON (the
default, for OpenWebRX's JsonParser) or plain text. All the decoding is done by
`LiveDecoder` in vara_turbo_decode.py; this file only moves bytes in and lines out.
"""
import argparse
import json
import os
import struct
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
import vara_turbo_decode as decoder


def wav_header(first):
    """(sample rate, channels, the audio that follows) if `first` starts a WAV stream, else (None, 1, first)."""
    if len(first) < 44 or first[:4] != b"RIFF" or first[8:12] != b"WAVE":
        return None, 1, first
    at, rate, channels = 12, None, 1
    while at + 8 <= len(first):
        name, size = first[at:at + 4], struct.unpack_from("<I", first, at + 4)[0]
        if name == b"fmt " and at + 24 <= len(first):
            _, channels, rate = struct.unpack_from("<HHI", first, at + 8)
        if name == b"data":
            return rate, max(1, channels), first[at + 8:]
        at += 8 + size
    return rate, max(1, channels), first[44:]


def compact(kind, text):
    """One short line for an event: kind, how well it was received, and what it says."""
    import re
    first = re.sub(r"  \[[^\]]+\]", "", text.splitlines()[0])
    if kind not in ("data", "callsign", "control", "morse", "tuning"):
        return first
    label, reception, says, small = (re.sub(r"\033\[[0-9;]*m", "", part) for part in decoder._row(kind, first))
    got = re.match(r"\s*(\d+/\d+)", reception)
    plain = lambda part: re.sub(r"[^\x20-\x7e]+", "", part).strip()          # web text panels may lack the symbols
    return "  ".join(part for part in (plain(label), got.group(1) if got else "", plain(says), plain(small)) if part)


def default_cache():
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "vara-by-ear", "seeds.txt")


def cached_seeds(path):
    """The seeds an earlier run learned, or None. Only a file that belongs to this user is believed."""
    try:
        if os.stat(path).st_uid != os.getuid():
            return None
        table, white = open(path).read().strip().split(",")
        return int(table, 16), int(white, 16)
    except (OSError, ValueError):
        return None


def keep_seeds(path, seeds):
    try:
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
            out.write(f"{seeds[0]:06x},{seeds[1]:06x}\n")
    except OSError:
        pass                                   # nowhere to keep them: they are learned again next time


def load_phrases(explicit=""):
    """Loads the phrase list, learning it from lessons.flac on the first run where that is possible."""
    beside, lessons = os.path.join(HERE, "phrases.bin"), os.path.join(HERE, "lessons.flac")
    path = explicit or beside
    if not explicit and not os.path.exists(beside) and os.path.exists(lessons):
        try:
            import learn_phrases
            learn_phrases.build([lessons], beside, lambda *_: None)
        except (OSError, SystemExit):
            pass                               # a read-only install: compressed text is shown as sent
    if os.path.exists(path):
        decoder.DICTIONARY = decoder.load_dictionary(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rate", type=int, default=12000, help="sample rate of raw input in Hz (a WAV stream says its own)")
    p.add_argument("--bw", default="500", help="bandwidths to look for, e.g. 500 or 500,2300,2750 (more is slower)")
    p.add_argument("--levels", default="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17")
    p.add_argument("--seeds", default="", help="TABLE,WHITENING generator states in hex; learned from the audio when not given")
    p.add_argument("--seed-cache", default=default_cache(), help="where learned seeds are kept between runs ('' for nowhere)")
    p.add_argument("--window", type=float, default=24.0)
    p.add_argument("--receiver", default="loop", choices=("plain", "trellis", "loop"))
    p.add_argument("--no-control", dest="control", action="store_false")
    p.add_argument("--dictionary", default="")
    p.add_argument("--text", dest="json", action="store_false", help="plain text lines, not JSON")
    p.add_argument("--format", choices=("s16", "f32"), default="s16", help="raw input samples: 16-bit integers (the default) or 32-bit floats")
    p.add_argument("--brief", action="store_true", help="with --text: one line per event, without its details")
    p.add_argument("--compact", action="store_true", help="with --text: one short line per event (time, kind, reception, contents), for narrow displays")
    a = p.parse_args()
    load_phrases(a.dictionary)

    seeds = tuple(int(v, 16) for v in a.seeds.split(",")) if a.seeds else cached_seeds(a.seed_cache) if a.seed_cache else None
    first = sys.stdin.buffer.read(4096)
    if not first:
        return
    wav_rate, channels, rest = wav_header(first)
    rate = wav_rate or a.rate
    options = SimpleNamespace(levels=a.levels, bw=a.bw, receiver=a.receiver, control=a.control, window=a.window, show=True)
    engine = decoder.LiveDecoder(options, rate, seeds)
    began, kept = time.time(), bool(seeds)

    def publish(events):
        nonlocal kept
        for at, kind, text in events:
            if kind == "seeds" and a.seed_cache and not kept:
                keep_seeds(a.seed_cache, engine.seeds)
                kept = True
            when = began + at
            if a.json:
                print(json.dumps({"mode": "VARA", "timestamp": int(when * 1000), "kind": kind, "text": text}, ensure_ascii=False), flush=True)
            else:
                print(f"{time.strftime('%H:%M:%S', time.localtime(when))}  {compact(kind, text) if a.compact else text.splitlines()[0] if a.brief else text}", flush=True)

    if seeds is None:
        publish([(0.0, "status", "waiting for tone-shift frames to learn the seeds from")])
    size, kind, scale = (4, "<f4", 1.0) if a.format == "f32" and not wav_rate else (2, "<i2", 32768.0)
    width, spare = size * channels, rest
    while True:
        usable = len(spare) // width * width
        if usable:
            samples = np.frombuffer(spare[:usable], kind).reshape(-1, channels)[:, 0].astype(np.float32) / scale
            publish(engine.feed(samples))
        more = sys.stdin.buffer.read(max(4096, rate * width // 2))
        if not more:
            break
        spare = spare[usable:] + more
    publish(engine.finish())


if __name__ == "__main__":
    main()
