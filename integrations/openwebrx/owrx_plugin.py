"""OpenWebRX / OpenWebRX+ pycsdr & mode integration for vara-by-ear.

Provides:
  * `VaraDecoderModule`: a `pycsdr` `PopenModule` taking `Format.SHORT` USB
    audio at the demodulator's sample rate and emitting newline-delimited JSON
    frames (`Format.CHAR`) for OpenWebRX's `JsonParser`.
  * `MODES`: `DigitalMode` entries for 2300/2750 Hz (`vara`) and 500 Hz
    (`vara500`) ready to append to `owrx/modes.py`.
"""
from __future__ import annotations

import os
import sys

STREAM_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vara_owrx_stream.py")


def build_vara_command(sample_rate: int = 12000, bw: str = "500", python_exe: str | None = None) -> list[str]:
    return [
        python_exe or sys.executable,
        "-u",
        STREAM_SCRIPT,
        "--rate",
        str(int(sample_rate)),
        "--bw",
        bw,
        "--json",
    ]


try:
    from pycsdr.modules import PopenModule
    from pycsdr.types import Format

    class VaraDecoderModule(PopenModule):
        """pycsdr module piping S16_LE USB audio into vara_owrx_stream.py."""

        def __init__(self, sample_rate: int = 12000, bw: str = "500"):
            self._sample_rate = sample_rate
            self._bw = bw
            super().__init__()

        def getInputFormat(self) -> Format:
            return Format.SHORT

        def getOutputFormat(self) -> Format:
            return Format.CHAR

        def getCommand(self) -> list[str]:
            return build_vara_command(self._sample_rate, self._bw)

except ImportError:
    VaraDecoderModule = None


def get_owrx_modes():
    """Returns OpenWebRX `DigitalMode` definitions when `owrx.modes` is importable."""
    from owrx.modes import Bandpass, DigitalMode

    return [
        DigitalMode(
            "vara",
            "VARA HF",
            underlying=["usb"],
            bandpass=Bandpass(100, 2900),
            requirements=["vara_by_ear"],
            service=True,
            squelch=False,
        ),
        DigitalMode(
            "vara500",
            "VARA 500",
            underlying=["usb"],
            bandpass=Bandpass(1200, 1800),
            requirements=["vara_by_ear"],
            service=True,
            squelch=False,
        ),
    ]
