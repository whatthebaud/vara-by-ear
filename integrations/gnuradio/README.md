# GNU Radio blocks

Two blocks, both Python only (no C++ and no build step):

- **VARA HF Decoder**: audio in, decoded frames out as messages.
- **VARA HF Display**: a table of the decoded frames for a QT GUI flowgraph.

![The example flowgraph's blocks, and its window while decoding: a waterfall above a table of decoded frames](../../docs/gnuradio.png)

Tested in GNU Radio 3.10.12 and in the 3.11 development branch, from Python
flowgraphs and from GNU Radio Companion.

## Setup

    export PYTHONPATH="/path/to/vara-by-ear/integrations/gnuradio:/path/to/vara-by-ear:${PYTHONPATH}"
    export GRC_BLOCKS_PATH="/path/to/vara-by-ear/integrations/gnuradio:${GRC_BLOCKS_PATH}"
    gnuradio-companion vara_by_ear_example.grc

`vara_by_ear_example.grc` plays `sample.flac` into the decoder and shows a
waterfall and the table of frames. In your own flowgraphs, both blocks are
under **[VARA]**.

## Ports

- **in** (float stream): upper sideband audio with the signal centered on
  1500 Hz, at `samp_rate` (any rate; 48 kHz needs no resampling).
- **text** (message): one line per decoded event.
- **frames** (message): a dictionary per event: `timestamp`, `clock`,
  `offset_s`, `kind`, and `text` with the frame's full details.

The display's **frames** input takes the decoder's **frames** output.

## Behavior

- Decoding runs in a separate process, so `work()` only queues audio.
- It looks for 500 Hz transmissions unless **Bandwidths** says otherwise.
- Events are reported while the flowgraph runs. What is still being decoded
  when a flowgraph stops is not delivered, so a file source should repeat or be
  followed by silence.
- If the decoder falls more than two minutes behind, audio is dropped and an
  event of kind `behind` says how much.
- Learned seeds are kept in `~/.cache/vara-by-ear/seeds.txt` unless **Seed
  cache** is set to something else.
