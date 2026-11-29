"""GNU Radio block for vara-by-ear: a sink that decodes VARA HF.

Give it upper sideband audio with the signal centered on 1500 Hz, as float32 at
`samp_rate`. Decoding runs in a separate process so that work() never blocks
the flowgraph; decoded events come out on two message ports, `text` and `frames`.

All the decoding is done by `LiveDecoder` in vara_turbo_decode.py. This file is
the block around it and the worker process that hosts it.
"""
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "integrations", "openwebrx"))

try:
    import pmt
    from gnuradio import gr
    BASE = gr.sync_block
except ImportError:                    # lets the worker and the queueing be tested where GNU Radio is not installed
    class BASE:
        def __init__(self, name="", in_sig=None, out_sig=None):
            self.sent = {}

        def message_port_register_out(self, port):
            self.sent[port] = []

        def message_port_pub(self, port, message):
            self.sent[port].append(message)

    pmt = SimpleNamespace(intern=lambda text: text, to_pmt=lambda value: value)


def worker(settings):
    """The decoding process: length-prefixed float32 blocks in on stdin, one JSON line per event out."""
    import vara_owrx_stream as stream
    import vara_turbo_decode as decoder
    cfg = json.loads(settings)
    stream.load_phrases(cfg["dictionary"])
    decoder.RAW = bool(cfg["raw"])
    seeds = tuple(int(v, 16) for v in cfg["seeds"].split(",")) if cfg["seeds"] else stream.cached_seeds(cfg["seed_cache"]) if cfg["seed_cache"] else None
    options = SimpleNamespace(levels=cfg["levels"], bw=cfg["bw"], receiver=cfg["receiver"], control=bool(cfg["control"]),
                              window=float(cfg["window"]), show=True)
    engine = decoder.LiveDecoder(options, int(cfg["samp_rate"]), seeds)
    began, kept = time.time(), bool(seeds)

    def send(events):
        nonlocal kept
        for at, kind, text in events:
            if kind == "seeds" and cfg["seed_cache"] and not kept:
                stream.keep_seeds(cfg["seed_cache"], engine.seeds)
                kept = True
            when = began + at
            sys.stdout.write(json.dumps({"timestamp": when, "clock": time.strftime("%H:%M:%S", time.localtime(when)),
                                         "offset_s": round(at, 3), "kind": kind, "text": text}, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    source = sys.stdin.buffer
    while True:
        head = source.read(4)
        if len(head) < 4:
            break
        size = struct.unpack("<I", head)[0]
        raw = source.read(size)
        if len(raw) < size:
            break
        send(engine.feed(np.frombuffer(raw, "<f4")))
    send(engine.finish())


class vara_decoder(BASE):
    """VARA HF decoder: float32 audio in, decoded events out as messages."""

    def __init__(self, samp_rate=48000, bw="500", levels="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17", seeds="", receiver="loop",
                 control=True, window=24.0, dictionary="", seed_cache=None, raw=False, log_stdout=True):
        super().__init__(name="VARA HF Decoder", in_sig=[np.float32], out_sig=None)
        import vara_owrx_stream as stream
        self.log_stdout = log_stdout
        self.port_frames, self.port_text = pmt.intern("frames"), pmt.intern("text")
        self.message_port_register_out(self.port_frames)
        self.message_port_register_out(self.port_text)
        cfg = dict(samp_rate=int(samp_rate), bw=bw, levels=levels, seeds=seeds.strip(), receiver=receiver, control=control,
                   window=float(window), dictionary=dictionary.strip(), raw=raw,
                   seed_cache=stream.default_cache() if seed_cache is None else seed_cache.strip())
        self.block_size = max(4096, int(samp_rate) // 2)
        self.staged, self.staged_size = [], 0
        self.waiting = queue.Queue(maxsize=240)            # two minutes of audio at half a second a block
        self.dropped, self.warned, self.stopped = 0, 0.0, False
        self.process = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--worker", json.dumps(cfg)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.writer.start()
        self.reader.start()

    def _publish(self, event):
        # The text port carries one line per event; the frames port carries all of it.
        line = f"{event['clock']}  {event['text'].splitlines()[0]}"
        if self.log_stdout:
            print(f"  {line}", flush=True)
        self.message_port_pub(self.port_text, pmt.intern(line))
        self.message_port_pub(self.port_frames, pmt.to_pmt(event))

    def _write(self):
        try:
            while True:
                block = self.waiting.get()
                if block is None:
                    break
                raw = block.astype("<f4", copy=False).tobytes()
                self.process.stdin.write(struct.pack("<I", len(raw)) + raw)
                self.process.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                self.process.stdin.close()
            except OSError:
                pass

    def _read(self):
        for line in self.process.stdout:
            try:
                self._publish(json.loads(line.decode("utf-8", errors="replace")))
            except (ValueError, KeyError):
                continue

    def work(self, input_items, output_items):
        samples = np.array(input_items[0], dtype=np.float32, copy=True)
        self.staged.append(samples)
        self.staged_size += len(samples)
        if self.staged_size >= self.block_size:
            block = np.concatenate(self.staged)
            self.staged, self.staged_size = [], 0
            try:
                self.waiting.put_nowait(block)
            except queue.Full:
                # The decoder cannot keep up. The audio is lost, and that is said, not hidden:
                # times after this point are early by the amount dropped.
                self.dropped += len(block)
                if time.time() - self.warned > 5.0:
                    self.warned = time.time()
                    self._publish({"timestamp": time.time(), "clock": time.strftime("%H:%M:%S"), "offset_s": 0.0, "kind": "behind",
                                   "text": f"decoder is behind: {self.dropped} samples dropped so far; narrow the bandwidths or levels"})
        return len(samples)

    def stop(self):
        if self.stopped:
            return True
        self.stopped = True
        if self.staged_size:
            try:
                self.waiting.put(np.concatenate(self.staged), timeout=2.0)
            except queue.Full:
                pass
        try:
            self.waiting.put(None, timeout=2.0)
        except queue.Full:
            pass
        self.writer.join(timeout=10.0)
        try:
            self.process.wait(timeout=60.0)
        except subprocess.TimeoutExpired:           # still decoding its last window: do not hang the flowgraph on it
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=5.0)
        return True


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
