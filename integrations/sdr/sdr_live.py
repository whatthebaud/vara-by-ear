#!/usr/bin/env python3
"""Live SDR bridge for vara-by-ear (GQRX, SDR++, KiwiSDR, and arbitrary-rate pipes).

Examples:
  # GQRX (click the 'UDP' button in GQRX's audio panel -> UDP 127.0.0.1:7355):
  python3 integrations/sdr/sdr_live.py --udp 7355

  # SDR++ (Network Sink -> UDP, 48000 Hz, PCM16, Mono):
  python3 integrations/sdr/sdr_live.py --udp 7355 --rate 48000

  # KiwiSDR via kiwiclient's kiwirecorder.py (netcat mode writes raw audio to standard output):
  python3 kiwirecorder.py -s KIWI_HOST -p 8073 -f 7105 -m usb -L 300 -H 2700 --nc --ncomp -r 48000 -q \
    | python3 integrations/sdr/sdr_live.py --stdin --rate 48000

  # Raw S16_LE mono pipe at a custom sample rate (e.g. 12000 or 16000 Hz):
  some-sdr-tool | python3 integrations/sdr/sdr_live.py --stdin --rate 16000
"""
from __future__ import annotations

import argparse
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
from math import gcd

import numpy as np
from scipy import interpolate, signal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DECODER_PY = os.path.join(REPO_ROOT, "vara_turbo_decode.py")


def _parse_host_port(spec: str, default_host: str = "127.0.0.1") -> tuple[str, int]:
    if ":" in spec:
        host, port_s = spec.rsplit(":", 1)
        return (host or default_host), int(port_s)
    return default_host, int(spec)


def _sniff_wav_header(first_bytes: bytes) -> tuple[int | None, int, bytes]:
    """If `first_bytes` begins with a RIFF/WAVE header, returns (sample_rate, channels, remainder)."""
    if len(first_bytes) < 44 or first_bytes[:4] != b"RIFF" or first_bytes[8:12] != b"WAVE":
        return None, 1, first_bytes
    pos, rate, channels = 12, None, 1
    while pos + 8 <= len(first_bytes):
        cid = first_bytes[pos : pos + 4]
        csz = struct.unpack_from("<I", first_bytes, pos + 4)[0]
        if cid == b"fmt " and pos + 24 <= len(first_bytes):
            _, channels, rate = struct.unpack_from("<HHI", first_bytes, pos + 8)
        if cid == b"data":
            return rate, max(1, channels), first_bytes[pos + 8 :]
        pos += 8 + csz
    return rate, max(1, channels), first_bytes[44:]


class _OverlapResampler48k:
    """Seamless streaming S16_LE -> 48 kHz S16_LE converter with overlap-save."""

    def __init__(self, in_rate: int, channels: int = 1):
        self.in_rate = int(in_rate)
        self.channels = int(channels)
        self._rem_bytes = b""
        self._samples = np.zeros(0, dtype=np.float32)
        self._in_cursor = 0
        self._out_emitted = 0
        self._pad = min(256, max(32, self.in_rate // 50))

    def _resample_block(self, x: np.ndarray) -> np.ndarray:
        g = gcd(48000, self.in_rate)
        up, down = 48000 // g, self.in_rate // g
        if up <= 320:
            return signal.resample_poly(x, up, down).astype(np.float32)
        coarse = int(round(48000 / self.in_rate))
        y = signal.resample_poly(x, coarse, 1) if coarse > 1 else x
        inter_rate = self.in_rate * max(1, coarse)
        n_out = int(round(len(x) * 48000.0 / self.in_rate))
        t_in = np.arange(len(y), dtype=np.float64) / inter_rate
        t_out = np.arange(n_out, dtype=np.float64) / 48000.0
        return interpolate.CubicSpline(t_in, y, extrapolate=True)(t_out).astype(np.float32)

    def push(self, raw: bytes, final: bool = False) -> bytes:
        buf = self._rem_bytes + raw
        frame_bytes = 2 * self.channels
        usable = (len(buf) // frame_bytes) * frame_bytes
        self._rem_bytes = buf[usable:]
        chunk = buf[:usable]

        if self.in_rate == 48000 and self.channels == 1:
            return chunk
        if chunk:
            s = np.frombuffer(chunk, dtype="<i2")
            if self.channels > 1:
                s = s.reshape(-1, self.channels)[:, 0]
            if self.in_rate == 48000:
                return s.astype("<i2").tobytes()
            self._samples = np.concatenate([self._samples, s.astype(np.float32) / 32768.0])

        total_in = self._in_cursor + len(self._samples)
        valid_in_end = total_in if final else max(0, total_in - self._pad)
        target_out_end = int(round(valid_in_end * 48000.0 / self.in_rate))
        if target_out_end <= self._out_emitted or len(self._samples) == 0:
            return b""

        y = self._resample_block(self._samples)
        buf_out_start = int(round(self._in_cursor * 48000.0 / self.in_rate))
        rel_lo = max(0, self._out_emitted - buf_out_start)
        rel_hi = min(len(y), target_out_end - buf_out_start)
        if rel_hi <= rel_lo:
            return b""
        piece = y[rel_lo:rel_hi]
        self._out_emitted = buf_out_start + rel_hi

        keep_from_in = max(self._in_cursor, int(self._out_emitted * self.in_rate / 48000.0) - self._pad)
        drop = keep_from_in - self._in_cursor
        if drop > 0:
            self._samples = self._samples[drop:]
            self._in_cursor += drop
        return (np.clip(piece, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Feed live audio from GQRX, SDR++, KiwiSDR, or arbitrary-rate stdin into vara_turbo_decode.py."
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--udp", metavar="[HOST:]PORT", help="Listen for UDP S16_LE audio (e.g. 7355 for GQRX / SDR++)")
    src.add_argument("--stdin", action="store_true", help="Read WAV or raw S16_LE PCM from standard input")
    ap.add_argument("--rate", type=int, default=48000, help="Input sample rate in Hz when raw PCM (default: 48000)")
    ap.add_argument("--channels", type=int, default=1, help="Input channels when raw PCM (default: 1)")
    ap.add_argument("--udp-timeout", type=float, default=0.0, help="Stop after N seconds of UDP silence (0 = run forever)")
    ap.add_argument("decoder_args", nargs=argparse.REMAINDER, help="Extra flags passed after `--` to vara_turbo_decode.py")
    args = ap.parse_args()

    extra = [a for a in args.decoder_args if a != "--"]
    cmd = [sys.executable, "-u", DECODER_PY, "-"] + extra
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        if args.udp:
            host, port = _parse_host_port(args.udp)
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            except OSError:
                pass
            if args.udp_timeout > 0:
                sock.settimeout(args.udp_timeout)
            sock.bind((host, port))
            print(f"listening for S16_LE UDP audio on {host}:{port} ({args.rate} Hz, {args.channels} ch)...", flush=True)

            # Drain the kernel UDP buffer on a dedicated thread so no datagrams are
            # dropped while vara_turbo_decode.py is busy (e.g. during seed search).
            # About a minute of audio may wait here. Past that the decoder is not keeping
            # up, and the oldest audio is dropped (and said so) so memory stays bounded.
            pkt_q: queue.Queue[bytes | None] = queue.Queue(maxsize=max(256, 60 * args.rate * 2 * args.channels // 1024))
            lost = [0, 0.0]

            def _udp_reader() -> None:
                while True:
                    try:
                        pkt, _ = sock.recvfrom(65536)
                    except (socket.timeout, OSError):
                        pkt_q.put(None)
                        break
                    if pkt:
                        try:
                            pkt_q.put_nowait(pkt)
                        except queue.Full:
                            try:
                                lost[0] += len(pkt_q.get_nowait())
                            except queue.Empty:
                                pass
                            pkt_q.put_nowait(pkt)
                            if time.time() - lost[1] > 5.0:
                                lost[1] = time.time()
                                print(f"(the decoder is behind: {lost[0]} bytes of audio dropped so far; narrow --bw or --levels)", flush=True)

            reader = threading.Thread(target=_udp_reader, daemon=True)
            reader.start()

            resamp = _OverlapResampler48k(args.rate, args.channels)
            batch = bytearray()
            target = max(4800, args.rate) * 2 * args.channels
            while True:
                pkt = pkt_q.get()
                if pkt is None:
                    break
                batch.extend(pkt)
                if len(batch) >= target:
                    out = resamp.push(bytes(batch))
                    batch.clear()
                    if out:
                        proc.stdin.write(out)
                        proc.stdin.flush()
            out = resamp.push(bytes(batch), final=True)
            if out:
                proc.stdin.write(out)
                proc.stdin.flush()
            sock.close()
        else:
            initial = sys.stdin.buffer.read(4096)
            if initial:
                wav_rate, wav_ch, body = _sniff_wav_header(initial)
                rate = wav_rate or args.rate
                ch = wav_ch if wav_rate else args.channels
                if wav_rate:
                    print(f"detected WAV stream on stdin: {rate} Hz, {ch} ch -> resampling to 48000 Hz", flush=True)
                resamp = _OverlapResampler48k(rate, ch)
                out = resamp.push(body)
                if out:
                    proc.stdin.write(out)
                    proc.stdin.flush()
                read_sz = max(8192, rate * 2 * ch)
                while True:
                    chunk = sys.stdin.buffer.read(read_sz)
                    if not chunk:
                        break
                    out = resamp.push(chunk)
                    if out:
                        proc.stdin.write(out)
                        proc.stdin.flush()
                tail = resamp.push(b"", final=True)
                if tail:
                    proc.stdin.write(tail)
                    proc.stdin.flush()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait()


if __name__ == "__main__":
    main()
