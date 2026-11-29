# OpenWebRX+ (`vara_owrx_stream.py`, `owrx_plugin.py`)

**Status: not yet run inside OpenWebRX.** `vara_owrx_stream.py` is tested on
its own (audio in, JSON lines out). `owrx_plugin.py` and the steps below were
written from OpenWebRX+'s structure and have not been tried against it. Treat
them as a starting point.

## The stream filter

`vara_owrx_stream.py` reads 16-bit mono audio on standard input at any sample
rate and writes one line per decoded event, as JSON or (`--text`) plain text:

    some-audio-source | python3 integrations/openwebrx/vara_owrx_stream.py --rate 12000 --text

- It looks for 500 Hz transmissions unless told otherwise (`--bw 500,2300,2750`).
  More bandwidths cost more time; with all three and every level, decoding runs
  slower than the audio arrives on an ordinary processor.
- Learned seeds are kept in `~/.cache/vara-by-ear/seeds.txt`, so later runs
  start decoding at once. Delete the file to learn them again, or give
  `--seed-cache ''` to keep nothing.
- If the install folder cannot be written, the phrase list cannot be learned on
  first run and compressed text is shown as sent. Run
  `python3 learn_phrases.py` once as a user who can write there.

## Wiring it into OpenWebRX+

`owrx_plugin.py` provides `VaraDecoderModule` (a `pycsdr` `PopenModule` that
runs the stream filter) and `get_owrx_modes()` (two `DigitalMode` entries,
`vara` and `vara500`).

1. Put this repository on the OpenWebRX host, for example at
   `/opt/vara-by-ear`, with numpy, scipy, numba and soundfile available to
   OpenWebRX's Python.
2. Register a feature check in `owrx/feature.py` that returns true when
   `/opt/vara-by-ear/integrations/openwebrx/vara_owrx_stream.py` exists.
3. Add the modes from `get_owrx_modes()` to `Modes.mappings` in `owrx/modes.py`.
4. In `owrx/dsp.py`, where secondary demodulators are chosen, map `vara` and
   `vara500` to `VaraDecoderModule(sample_rate=...)` followed by `JsonParser`.
