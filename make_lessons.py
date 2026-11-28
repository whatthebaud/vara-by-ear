#!/usr/bin/env python3
"""Makes a lesson recording: audio from which learn_phrases.py can learn the
whole text-compression phrase list.

    python3 make_lessons.py OUTPUT.flac [--phrases phrases.bin] [--seeds TABLE,WHITENING]

It needs a phrase list to teach, and the two seeds to make frames with. The
phrase list is phrases.bin (learned on the decoder's first run). The seeds are
given with --seeds as the decoder prints them, or are learned from the
lessons.flac beside this script.

The lessons are designed for the learner: one repeated entry per book to
start with, then every other entry once, each followed by entries already
taught. What follows each new entry is chosen by running the learner's own
rule on it, so that the rule finds exactly that entry. Before any audio is
written the whole design is run through the learner and must give back the
phrase list unchanged.
"""
import argparse
import os
import random
import sys
from collections import deque

import numpy as np
import soundfile
from scipy.signal import resample_poly

import learn_phrases
import vara_turbo_decode as v

LEVEL = 12                               # 2300 Hz, OFDM with PSK cells
RATE_OUT = 8000


def load(path):
    """{book: {code: (text, next book)}} from a phrase file."""
    states, _ = v.load_dictionary(path)
    return {n: {c: (p or b"", nxt or n) for c, (p, nxt) in states[n]["codes"].items()} for n in range(1, 9)}


def primitive(p):
    return not any(len(p) % w == 0 and p == p[:w] * (len(p) // w) for w in range(1, len(p)))


def design(truth, room_bits):
    """[(start book, [(book, code)])]: first one repeated entry per book, then every other
    entry once, each followed by known entries of the book it leads to. The entries that
    follow are chosen by running the learner's own rule on them, so that it finds exactly
    the real entry."""
    r = random.Random(5)
    seed = {}
    for n, book in truth.items():
        # A first entry that no other book's first entry could be mistaken for.
        taken = {(seed[k], truth[k][seed[k]][0]) for k in seed}
        stay = [(len(c) / len(p), c) for c, (p, nxt) in book.items()
                if nxt == n and p and primitive(p) and len(set(c)) > 1 and (c, p) not in taken
                and not any(c.startswith(t) or t.startswith(c) for t, _ in taken)]
        seed[n] = max(stay)[1]
    frames = [(n, [(n, seed[n])] * 5) for n in truth]
    taught = {(n, seed[n]) for n in truth}
    known = {n: {seed[n]: truth[n][seed[n]]} for n in truth}

    def left(n):
        return [c for c in truth[n] if (n, c) not in taught]

    def lesson(cur, code):
        """The entry and the known entries to send after it, or None if no choice makes the learner certain."""
        phrase, nxt = truth[cur][code]
        stays = [c for c, (_, x) in known[nxt].items() if x == nxt]
        for _ in range(60):
            tail = []
            while sum(len(c) for c in tail) < learn_phrases.LOOK + 8:
                tail.append(r.choice(stays))
            bits = code + "".join(tail)
            text = phrase + b"".join(truth[nxt][c][0] for c in tail)
            if learn_phrases.find_entry(known, cur, bits, 0, text, 0) == (code, phrase, nxt):
                return [(cur, code)] + [(nxt, c) for c in tail]
        return None

    def path(start):
        """Known entries leading from `start` to a book that still has something to teach."""
        seen, queue = {start}, deque([(start, [])])
        while queue:
            n, way = queue.popleft()
            if left(n):
                return way
            for c, (_, nxt) in truth[n].items():
                if (n, c) in taught and nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, way + [(n, c)]))
        return None

    current, stuck = None, 0
    while any(left(n) for n in truth):
        if current is None:
            cur = max(truth, key=lambda n: len(left(n)))
            current = (cur, [])
            frames.append(current)
        if not left(cur):
            way = path(cur)
            if not way:
                current = None
                continue
            current[1].extend(way)
            cur = truth[way[-1][0]][way[-1][1]][1]
        order = sorted(left(cur), key=lambda c: (truth[cur][c][1] != cur, -len(left(truth[cur][c][1])), r.random()))
        step = next((s for s in (lesson(cur, c) for c in order) if s), None)
        if step is None:
            stuck += 1
            if stuck > 40:
                raise SystemExit(f"no lesson the learner is certain of for book {cur}: {len(left(cur))} entries left")
            current = None                                  # try from another book; more will be known later
            continue
        if sum(len(c) for _, c in current[1]) + sum(len(c) for _, c in step) > room_bits:
            current = (cur, [])
            frames.append(current)
        current[1].extend(step)
        code = step[0][1]
        taught.add((cur, code))
        known[cur][code] = truth[cur][code]
        cur = truth[cur][code][1]
    return [f for f in frames if f[1]]


def as_pairs(truth, frames):
    return [(start, "".join(c for _, c in entries), b"".join(truth[n][c][0] for n, c in entries)) for start, entries in frames]


def data_frame(level, payload, compressed, counter):
    size = level.frame_bytes
    assert len(payload) <= size - 5, (len(payload), size)
    field = payload + b"\x14" + bytes([0x80 | (counter & 0x0F)])
    field += bytes(size - 3 - len(field))
    body = field + bytes([0x20 if compressed else 0x00])
    return body + v.crc16(body).to_bytes(2, "big")


def coded(level, frame, white):
    info = np.zeros(level.k, np.uint8)
    usable = level.frame_bytes * 8
    info[:usable] = np.unpackbits(np.frombuffer(frame, np.uint8)) ^ white[:usable]
    return v.turbo_encode(info, level)


def ofdm_audio(level, frame, white, phasors):
    tx = coded(level, frame, white)
    rows = level.symbols - 1
    points = np.array(v.PSK_POINTS[level.bps])
    cells = np.ones((rows, level.carriers), complex)
    per = (rows - 1 - level.nmarkers) * level.bps
    for c in range(level.carriers):
        bits, at = tx[c * per:(c + 1) * per], 0
        marks = {m - v.OFDM_MARKER_SHIFT for m in level.markers[c]}
        for r in range(1, rows):
            if r in marks:
                cells[r, c] = cells[r - 1, c]
                continue
            label = int("".join(str(int(b)) for b in bits[at:at + level.bps]), 2)
            at += level.bps
            cells[r, c] = cells[r - 1, c] * points[label]
    grid = cells * np.conj(phasors[level.first:level.first + level.carriers, :rows].T)
    out = []
    for r in range(rows):
        spectrum = np.zeros(513, complex)
        spectrum[level.first:level.first + level.carriers] = grid[r]
        symbol = np.fft.irfft(spectrum, 1024)
        out.append(np.concatenate([symbol[-128:], symbol]))
    x = np.concatenate(out)
    return x / np.abs(x).max()


def fsk_audio(level, frame, white):
    tx = coded(level, frame, white)
    nbins = level.last - level.first + 1
    length = 16 * level.sps
    pilots = dict(zip(level.pilot_at, level.pilot_value))
    out, at, time = [], 0, np.arange(length) / 48000.0
    for i in range(level.symbols - 1):
        if i in pilots:
            value = pilots[i]
        else:
            value = v.GRAY[int("".join(str(int(b)) for b in tx[at:at + level.bps]), 2)]
            at += level.bps
        tone = level.first + (level.hops[i] + level.step * value - level.first) % nbins
        out.append(np.sin(2 * np.pi * tone * 3000.0 / level.sps * time))
    return np.concatenate(out)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output")
    p.add_argument("--phrases", default=os.path.join(here, "phrases.bin"))
    p.add_argument("--seeds", help="TABLE,WHITENING generator states in hex; learned from lessons.flac when not given")
    a = p.parse_args()
    if a.seeds:
        table_state, white_state = (int(s, 16) for s in a.seeds.split(","))
    else:
        found = v.learn_seeds(v.read_wav(os.path.join(here, "lessons.flac")), lambda *_: None)
        if not found:
            raise SystemExit("the seeds could not be learned from lessons.flac; give them with --seeds")
        table_state, white_state = found
        print(f"seeds learned from lessons.flac: {table_state:06x},{white_state:06x}")
    truth = load(a.phrases)
    level = v.build_levels(LEVEL, table_state, 2300)[LEVEL]
    room = level.frame_bytes - 5
    frames = design(truth, room * 8 - 3 - 8)
    pairs = as_pairs(truth, frames)
    learned = learn_phrases.learn(pairs)
    print(f"design: {len(pairs)} compressed frames, {sum(len(b) for _, b, _ in pairs) // 8} bytes compressed, {sum(len(t) for _, _, t in pairs)} bytes of text")
    if learned != truth:
        raise SystemExit("the learner does not get the phrase list back from this design; nothing written")
    print(f"the learner gets all {sum(map(len, truth.values()))} entries back from the design")

    white = v.whitening(level.k, white_state)
    phasors = v.ofdm_phasors(white_state)
    slow = v.build_levels(1, table_state, 500)[1]
    gap = np.zeros(int(0.4 * 48000))
    audio, counter = [gap], 0
    for note in (b"lessons", b"plain", b"packed"):                    # tone-shift frames: the seeds are learned from these
        audio += [0.5 * fsk_audio(slow, data_frame(slow, note, False, counter), white), gap]
        counter += 1
    sent = 0
    for start, bits, text in pairs:
        for at in range(0, max(len(text), 1), room):
            audio += [0.5 * ofdm_audio(level, data_frame(level, text[at:at + room], False, counter), white, phasors), gap]
            counter += 1
            sent += 1
        packed = format(start - 1, "03b") + bits
        packed += ("0" if packed[-1] == "1" else "1") * (8 - len(packed) % 8)
        payload = int(packed, 2).to_bytes(len(packed) // 8, "big")
        audio += [0.5 * ofdm_audio(level, data_frame(level, payload, True, counter), white, phasors), gap]
        counter += 1
        sent += 1
    x = resample_poly(np.concatenate(audio), 1, 48000 // RATE_OUT)
    soundfile.write(a.output, (x * 32767 * 0.9).astype(np.int16), RATE_OUT, subtype="PCM_16")
    print(f"{sent} OFDM frames and 3 tone-shift frames, {len(x) / RATE_OUT:.0f} s of audio written to {a.output}")


if __name__ == "__main__":
    main()
