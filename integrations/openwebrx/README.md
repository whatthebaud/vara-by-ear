# OpenWebRX+

Adds two digital modes to OpenWebRX+, **VARA HF** and **VARA HF 500**. Decoded
frames appear in the digital-modes text panel.

![OpenWebRX+ tuned to a VARA HF signal, with decoded frames in the text panel](../../docs/openwebrx.png)

Tested against the current OpenWebRX+ source (with its csdr and pycsdr), fed
from a recording played as a receiver.

## Install

1. Put the stream filter on the path as `vara-by-ear-stream`, for the user
   OpenWebRX+ runs as:

       printf '#!/bin/sh\nexec python3 /opt/vara-by-ear/integrations/openwebrx/vara_owrx_stream.py "$@"\n' \
           | sudo tee /usr/local/bin/vara-by-ear-stream && sudo chmod +x /usr/local/bin/vara-by-ear-stream

2. Copy `vara.py` into OpenWebRX+ as `csdr/chain/vara.py`.
3. Apply `openwebrx-plus.patch` in the OpenWebRX+ folder (`patch -p1 < openwebrx-plus.patch`).
   It adds the two modes, selects the decoder for them and adds a feature
   check for the command.
4. Run `python3 learn_phrases.py` once in the vara-by-ear folder as a user who
   can write there, so compressed text can be expanded.
5. Restart OpenWebRX+. The modes are under **DIG**.

## Notes

- **VARA HF 500** looks only for 500 Hz transmissions and keeps up easily.
  **VARA HF** looks for all three bandwidths; on a slower machine it can fall
  behind the audio, and says so in the panel.
- Seeds learned from the air are kept in `~/.cache/vara-by-ear/seeds.txt` of
  the user OpenWebRX+ runs as, so later sessions decode at once.
- The patch is against OpenWebRX+ as of November 2026. If it no longer applies,
  the three edits are small: one entry each in `owrx/modes.py`,
  `owrx/dsp.py` and `owrx/feature.py`.

## The stream filter on its own

`vara_owrx_stream.py` reads audio on standard input at any sample rate and
writes one line per decoded event:

    some-audio-source | python3 integrations/openwebrx/vara_owrx_stream.py --rate 12000 --text --compact

`--format f32` takes 32-bit float samples; without `--text` the output is JSON.
