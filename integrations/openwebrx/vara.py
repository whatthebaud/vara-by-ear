"""VARA HF for OpenWebRX+: copy this file to csdr/chain/vara.py in OpenWebRX+.

It runs vara-by-ear's stream filter on the demodulated sideband audio and
passes its text on, so decoded frames appear in the digital-modes text panel.
The command `vara-by-ear-stream` must be on the path (see the README).
"""
from csdr.chain.demodulator import FixedAudioRateChain, SecondaryDemodulator
from pycsdr.modules import ExecModule
from pycsdr.types import Format


class VaraModule(ExecModule):
    def __init__(self, sampleRate: int = 12000, bandwidths: str = "500"):
        cmd = ["vara-by-ear-stream", "--rate", str(sampleRate), "--format", "f32", "--bw", bandwidths, "--text", "--compact"]
        super().__init__(Format.FLOAT, Format.CHAR, cmd)


class VaraDemodulator(SecondaryDemodulator, FixedAudioRateChain):
    def __init__(self, bandwidths: str = "500"):
        self.sampleRate = 12000
        super().__init__([VaraModule(self.sampleRate, bandwidths)])

    def getFixedAudioRate(self) -> int:
        return self.sampleRate

    def supportsSquelch(self) -> bool:
        return False
