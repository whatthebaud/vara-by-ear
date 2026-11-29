# Live from an SDR program (`sdr_live.py`)

Feeds audio from GQRX, SDR++ or any pipe into the decoder, at whatever sample
rate it arrives. Nothing else is needed: no netcat, sox or ffmpeg.

Tune in **USB**, 1.5 kHz below the center of the signal, with the filter wide
enough for it (500 Hz, or 2300 or 2750 Hz).

## GQRX

Click the **UDP** button in GQRX's audio panel (it sends 48 kHz mono to
`127.0.0.1:7355`), then:

    python3 integrations/sdr/sdr_live.py --udp 7355

## SDR++

Add a **Network Sink**: UDP, port 7355, PCM16, mono, 48000 Hz. Then:

    python3 integrations/sdr/sdr_live.py --udp 7355 --rate 48000

## Any pipe

Raw 16-bit mono at any rate, or a stream that starts with a WAV header (which
says its own rate):

    some-audio-source | python3 integrations/sdr/sdr_live.py --stdin --rate 16000

## Decoder options

Anything after `--` goes to `vara_turbo_decode.py`:

    python3 integrations/sdr/sdr_live.py --udp 7355 -- --bw 500 --brief

## Notes

- If the decoder cannot keep up with the audio, the oldest audio is dropped
  and a line says so. Narrowing `--bw` or `--levels` makes it faster.
- Tested here on a 12001 Hz WAV stream and a 48 kHz UDP stream made from
  `sample.flac`. Not yet tried against GQRX or SDR++ themselves.
