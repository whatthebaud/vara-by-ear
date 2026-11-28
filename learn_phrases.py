#!/usr/bin/env python3
"""Learns the text-compression phrase list from recordings and writes phrases.bin.

    python3 learn_phrases.py [RECORDING ...] [-o phrases.bin]

With no recording named it uses lessons.flac, kept beside this script.

VARA shortens text with a fixed list of phrases and bit codes, arranged in
eight books. Unlike everything else the decoder needs, that list is not
generated from a seed, so it cannot be worked out from an arbitrary signal.
It can be learned from messages that were sent twice: once as plain text and
once compressed. A recording of such messages is all this program needs; it
contains no phrases and no codes of its own.

A recording is read as a sequence of data frames. Plain frames are collected
as text; each compressed frame is then the compressed form of the text
collected since the previous one. Learning uses two rules:

  * A frame that is one piece of text repeated, whose bits are one pattern
    repeated the same number of times, gives an entry outright: that pattern
    means that text, and the book stays the same.
  * Otherwise the frame is read with what is already known until something
    unknown is met. Every way of cutting off a code and a piece of text there
    is tried, with every book as the one that follows; the cut is right when
    the next stretch of bits then reads, with known entries, as exactly the
    text that follows. That gives the code, its text and its next book.

Each new entry lets the frame be read further, so one frame can teach many.
"""
import argparse
import json
import os
import sys
import zlib

LOOK = 32            # bits that must read correctly after a new entry before it is accepted
LONGEST_CODE = 16
LONGEST_TEXT = 48


def read(known, book, bits, b, text, t, need):
    """Reads on from (book, b, t) with known entries. True if at least `need`
    more bits read as the text that is there, or the frame ends cleanly first."""
    stop = b + need
    while b < stop:
        if b == len(bits):
            return t == len(text)
        for code, (phrase, nxt) in known[book].items():
            if bits.startswith(code, b):
                break
        else:
            return False
        if not text.startswith(phrase, t):
            return False
        b, t, book = b + len(code), t + len(phrase), nxt
    return True


def find_entry(known, book, bits, b, text, t):
    """The unknown entry at (b, t) of a frame being read in `book`: (code, text, next book) or None."""
    for size in range(1, min(LONGEST_CODE, len(bits) - b) + 1):
        code = bits[b:b + size]
        if any(c.startswith(code) or code.startswith(c) for c in known[book]):
            continue
        fits = [(code, text[t:t + width], nxt)
                for width in range(0, min(LONGEST_TEXT, len(text) - t) + 1)
                for nxt in range(1, 9)
                if known[nxt] and read(known, nxt, bits, b + size, text, t + width, LOOK)
                and (width or nxt != book)]
        if fits:
            # The shortest code that fits is the entry, with the shortest text
            # that fits it: longer ones only swallow what follows. It must
            # then point to one book only.
            shortest = [f for f in fits if len(f[1]) == len(fits[0][1])]
            return shortest[0] if len(shortest) == 1 else None
    return None


def learn(frames, say=print):
    """frames: [(book the frame starts in, its bits, its text)]. Returns {book: {code: (text, next book)}}."""
    known = {n: {} for n in range(1, 9)}
    for number, (book, bits, text) in enumerate(frames, 1):
        b = t = 0
        while b < len(bits):
            hit = next(((c, p, n) for c, (p, n) in known[book].items() if bits.startswith(c, b)), None)
            if hit:
                code, phrase, nxt = hit
                if not text.startswith(phrase, t):
                    say(f"frame {number}: a learned entry does not fit the text at bit {b}; the rest of the frame is skipped")
                    break
                b, t, book = b + len(code), t + len(phrase), nxt
                continue
            found = None
            if b == 0 and text:
                # The whole frame is one piece of text repeated.
                for width in range(1, len(text) // 4 + 1):
                    times = len(text) // width
                    if len(text) % width == 0 and text == text[:width] * times and len(bits) % times == 0:
                        size = len(bits) // times
                        if bits == bits[:size] * times and size <= LONGEST_CODE:
                            found = (bits[:size], text[:width], book)
                        break
            if not found:
                found = find_entry(known, book, bits, b, text, t)
            if not found:
                say(f"frame {number}: nothing certain can be learned at bit {b} of {len(bits)}; the rest of the frame is skipped")
                break
            code, phrase, nxt = found
            known[book][code] = (phrase, nxt)
            b, t, book = b + len(code), t + len(phrase), nxt
    return known


def save(books, path):
    """Writes the phrase file the decoder reads: zlib-packed JSON, one decoding tree per book."""
    def tree(codes, prefix=""):
        if prefix in codes:
            phrase, nxt = codes[prefix]
            return [phrase.decode("latin-1") if phrase else None, nxt]
        if not any(c.startswith(prefix) for c in codes):
            return None
        return [tree(codes, prefix + "0"), tree(codes, prefix + "1")]

    groups = [tree(books[n]) if books.get(n) else None for n in range(1, 9)]
    # Written beside the destination and moved into place, so an interrupted run
    # cannot leave half a file where a good one was.
    scratch = f"{path}.{os.getpid()}.tmp"
    with open(scratch, "wb") as out:
        out.write(zlib.compress(json.dumps(groups, separators=(",", ":")).encode(), 9))
    os.replace(scratch, path)


def entries_in(path):
    """How many entries an existing phrase file holds (0 if it is missing or unreadable)."""
    def count(node):
        if node is None:
            return 0
        return 1 if len(node) == 2 and isinstance(node[1], int) else count(node[0]) + count(node[1])
    try:
        return sum(count(group) for group in json.loads(zlib.decompress(open(path, "rb").read())))
    except (OSError, ValueError, zlib.error):
        return 0


def lessons(frames):
    """Data frames in the order sent -> [(start book, bits, text)]: each compressed
    frame with the plain text sent since the one before."""
    out, text = [], b""
    for frame in frames:
        control, field = frame[-3], frame[:-3]
        payload = field[:len(field) - (1 if control & 2 else 0)]
        if not control & 1:
            end = payload.rfind(b"\x14")
            payload = payload[:end] if end >= 0 else b""
        if not control & 0x20:
            text += payload
            continue
        bits = bin(int.from_bytes(payload, "big"))[2:].zfill(8 * len(payload))
        bits = bits.rstrip(bits[-1])                            # the padding is a run of equal bits
        out.append((int(bits[:3], 2) + 1, bits[3:], text))
        text = b""
    return out


def frames_in(path, say=print):
    """The 2300 Hz OFDM data frames of a recording, in order, read with the decoder."""
    import numpy as np
    import vara_turbo_decode as decoder
    x = decoder.read_wav(path)
    say(f"{path}: {len(x) / 48000:.1f} s; learning the seeds from it")
    seeds = decoder.learn_seeds(x, lambda *_: None)
    if not seeds:
        raise SystemExit("the seeds could not be learned from this recording (it needs tone-shift frames)")
    table_state, white_state = seeds
    say(f"  table seed state 0x{table_state:06x}, whitening seed state 0x{white_state:06x}")
    x = np.concatenate([np.zeros(48000, np.float32), x, np.zeros(48000, np.float32)])
    levels = decoder.build_levels(14, table_state, 2300)
    white = decoder.whitening(max(lv.k for lv in levels.values()), white_state)
    phasors, grids, found = decoder.ofdm_phasors(white_state), {}, []
    for number in range(10, 15):
        for when, _, _, frame, _ in decoder.ofdm_receive(grids, x, levels[number], phasors, white, "plain"):
            found.append((when, frame))
    return [frame for _, frame in sorted(found)]


def build(recordings, output, say=print, replace=False):
    frames = []
    for path in recordings:
        frames += frames_in(path, say)
    pairs = lessons(frames)
    say(f"{len(frames)} data frames, {len(pairs)} of them compressed, {sum(len(t) for _, _, t in pairs)} bytes of text")
    books = learn(pairs, say)
    learned, had = sum(len(v) for v in books.values()), entries_in(output)
    if not learned:
        raise SystemExit(f"nothing could be learned from {', '.join(recordings)} (it needs messages sent plain and then compressed); {output} was not touched")
    if learned < had and not replace:
        raise SystemExit(f"{learned} entries learned, but {output} already holds {had}: it was not replaced (give --replace to do so anyway)")
    save(books, output)
    say(f"{learned} entries in {sum(1 for v in books.values() if v)} books written to {output}")
    return books


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", nargs="*", default=[os.path.join(here, "lessons.flac")])
    p.add_argument("-o", "--output", default=os.path.join(here, "phrases.bin"))
    p.add_argument("--replace", action="store_true", help="write the result even if the existing file holds more entries")
    a = p.parse_args()
    build(a.recordings, a.output, replace=a.replace)


if __name__ == "__main__":
    sys.exit(main())
