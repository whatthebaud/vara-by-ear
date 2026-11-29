<p align="center">
  <img src="docs/logo.png" alt="vara-by-ear" width="820">
</p>

<p align="center">
  <b>Decodes VARA HF transmissions from a recording or a live audio stream.</b><br>
  No tables, seeds, codewords or phrase lists inside. It works them out from the signal.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3-ff5d8f?style=flat-square" alt="Python 3">
  <img src="https://img.shields.io/badge/license-MIT-3ddc97?style=flat-square" alt="MIT license">
  <img src="https://img.shields.io/badge/tables%20built%20in-none-ffb000?style=flat-square" alt="No tables built in">
  <img src="https://img.shields.io/badge/radio%20needed-no-b388ff?style=flat-square" alt="No radio needed">
</p>

---

## 👂 Hear it work

`sample.flac` is 42 seconds received off the air on 40 meters through a
KiwiSDR: three stations' beacons. The decoder is given nothing but the audio.

![The decoder's colored output on sample.flac, with the ends of the callsigns covered](docs/terminal.png)

<sub>The ends of the callsigns, and the three payload bytes that carry them, are covered in this picture. The decoder shows them in full.</sub>


![Spectrogram of sample.flac: three tone-shift data frames and two control frames, with the pilot tones the seed search finds circled](docs/sample-spectrogram.png)

## 🚀 Quick start

    pip install numpy scipy numba soundfile
    git clone https://github.com/whatthebaud/vara-by-ear
    cd vara-by-ear
    python3 vara_turbo_decode.py sample.flac

The first run takes about a minute: it learns the phrase list from
`lessons.flac`, then the two seeds from the sample, then decodes it.

## 🎛️ Use

Input is upper sideband receiver audio with the signal centered on 1500 Hz.

| To do this | Run |
|---|---|
| Decode a recording (any file libsndfile reads, any sample rate) | `python3 vara_turbo_decode.py recording.wav` |
| Decode a live stream (raw 48 kHz, 16-bit, mono) | `some-audio-source \| python3 vara_turbo_decode.py -` |
| Skip the seed search with the states an earlier run printed | `python3 vara_turbo_decode.py recording.wav --seeds TABLE,WHITENING` |
| Also print every frame's bytes and every control frame's tones | `python3 vara_turbo_decode.py recording.wav --raw` |
| One line per frame, without contents | `python3 vara_turbo_decode.py recording.wav --brief` |
| Save what was received: each transmission's data, files sent inside it, and the broadcasts | `python3 vara_turbo_decode.py recording.wav --save received/` |
| Force color on or off (it is on by default in a terminal) | `--color always` or `--color never` |
| See every option | `python3 vara_turbo_decode.py --help` |

### 📡 Live from a public KiwiSDR, with no radio of your own

Using [kiwiclient](https://github.com/jks-prv/kiwiclient). The frequency is the
dial frequency in kHz, 1.5 kHz below the center of the signal:

    python3 kiwirecorder.py -s KIWI_HOST -p 8073 -f 7105 -m usb -L 300 -H 2700 \
        --nc --ncomp -r 48000 -q | python3 vara_turbo_decode.py -

## 🔌 Integrations

| | |
|---|---|
| [GNU Radio](integrations/gnuradio/) | A decoder block, a display block and an example flowgraph. Tested in 3.10 and the 3.11 development branch. |
| [GQRX, SDR++ and pipes](integrations/sdr/) | Feeds UDP audio or any pipe into the decoder, at any sample rate. |
| [OpenWebRX+](integrations/openwebrx/) | Two digital modes, added with a small patch. Tested against the current source. |

![The GNU Radio example: its blocks, and its window while decoding](docs/gnuradio.png)

![OpenWebRX+ decoding a VARA HF signal](docs/openwebrx.png)

## 📦 What it decodes

| | | |
|:-:|---|---|
| 🟧 | **Data&nbsp;frames** | Every level at 500, 2300 and 2750 Hz<br>Tone-shift, PSK, and OFDM with PSK, 16QAM and 32QAM<br>Verified by checksum, even with the start or end missing |
| 🟨 | **Callsigns** | The callsign frame after a CQ<br>Connection headers |
| 🟥 | **Control&nbsp;frames** | All three formats and tone sets<br>Named once two different frames of a session are heard:<br>connect, start level, acknowledge, break, go-ahead |
| 📣 | **Broadcasts** | Unconnected (KISS) broadcasts, single or multi-block<br>AX.25 addresses and digipeaters, APRS positions and messages<br>Chat-program beacons and CQs, with callsign and grid |
| 🟩 | **Compressed&nbsp;text** | Expanded with a phrase list learned from a recording |
| 💬 | **Messages&nbsp;and&nbsp;files** | A transmission's data put back together in order<br>Chat messages: text, signal reports, station details, requests<br>Files saved when their checksum shows all of it arrived |
| 🟪 | **1500&nbsp;Hz&nbsp;tone** | Morse identification at the end of a session<br>The tuning tone |

## 🧭 How it works

![How it works: data frames, control frames, text compression and the 1500 Hz tone, with the steps that are learned from the signal outlined](docs/how-it-works.png)

## 🔑 How it finds the seeds

- **Table seed.** For each of the 65,536 states the generator's seeding
  routine can produce, the hop pattern and pilots of a tone-shift level are
  generated and laid over the audio. Only the right one makes the pilot tones
  line up, and ties are settled by decoding.
- **Whitening seed.** The frames found that way are turbo-decoded and each of
  the 65,536 candidate whitening sequences is tried. Only the right one makes
  the checksums pass and leaves the frames' padding empty.

![Pilot tones that line up for each of the 65,536 candidate table seed states, on sample.flac: six reach 24 of 24, no other passes 16](docs/seed-search.png)

Everything else (whitening sequence, interleavers, hop patterns, pilots, phase
tables, control codebooks) is generated from those two. A control frame is
recognized by its shape, the generator state behind its codeword is found by
trying all 2^24 states, and a session's key is found by running that state
back to where the session's codebook began.

## 🗜️ Text compression

VARA shortens text with a fixed list of about 500 phrases and bit codes, kept
in eight books. Everything else the decoder needs comes from the two seeds;
this list does not, so it is **learned from a recording** in which every
message was sent twice: once plain, once compressed.

![One lesson: the letters of a word above their bit codes; two already learned, one new, and the two after it confirming where the new code ends. Beside it, the eight books of the list with their sizes](docs/text-compression.png)

**How a lesson is read**

1. The frame is read with what is already known, until something new is met.
2. Every way of cutting off a code and a piece of text there is tried, with
   every book as the one that follows.
3. Only one cut lets the next bits read, with known entries, as exactly the
   text that follows. That cut is the new entry.

Each new entry lets the frame be read further, so one frame teaches many. To
get started, each book has one frame that is a single piece of text repeated,
which gives its first entry outright.

**The recording**

| | |
|---|---|
| `lessons.flac` | 2 minutes, 1.3 MB |
| What is in it | 25 data frames of lessons, and 3 tone-shift frames the seeds are learned from |
| What comes out | all 515 entries, in about 15 seconds, on the first run |
| Kept as | `phrases.bin`, beside the script (delete it to learn again) |

**Commands**

    python3 learn_phrases.py                      # learn from lessons.flac
    python3 learn_phrases.py my-recording.wav     # learn from your own recordings
    python3 make_lessons.py new-lessons.flac      # make a lesson recording from a learned list

`make_lessons.py` designs its lessons by running the learner's own rules on
each one, and writes nothing unless the whole design gives the list back
unchanged.

## 📝 Notes

- Learning the seeds needs tone-shift frames in the audio (the slow levels
  used by CQ, unconnected traffic and the start of every connection), and two
  of them at one level. Use `--seeds` when a recording has none.
- The first run learns the phrase list from `lessons.flac` (about 15 seconds)
  and keeps it in `phrases.bin`. Delete that file to learn it again.
- The seed search uses every processor core for a minute or two.

## ⚖️ License

MIT. See `LICENSE`.
