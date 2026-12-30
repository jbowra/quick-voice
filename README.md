<img src="assets/banner.png" alt="Quick Voice. Text in, voiceover out, all on your own computer. Four waveforms of the same line, one picked out.">

Quick Voice is a small, fast voice generator for video voiceovers. Give it text, get back a WAV in a voice you saved. It's one Python file, with no app and no account, and your words and voice never leave your computer.

**[Install](#install)** · **[Use](#use)** · **[Options](#options)** · **[For AI agents](#for-ai-agents)** · **[Credits](#credits)**

> [!IMPORTANT]
> **Non-commercial use only.** This code is Apache 2.0, but the OmniVoice model it downloads is licensed for non-commercial use, and its audio part has [its own terms](https://huggingface.co/k2-fsa/OmniVoice/tree/main/audio_tokenizer). That rules out monetised videos and client work.

## Why it's quick

It runs [OmniVoice](https://github.com/k2-fsa/OmniVoice) with a faster inner loop.

<img src="assets/speed.png" alt="Time to make four takes of a 3-second line. Quick Voice, all four together: 3.7 seconds. OmniVoice's own loop, one after another: 9.6 seconds.">

*Average over 16 takes of 4 lines on an RTX 3070 under Windows 11, with the model already loaded.*

- **Several takes at once.** Good voiceovers come from choosing between takes, so it can make four side by side.
- **No wasted work.** OmniVoice pads nearly half of every step with blanks. Quick Voice doesn't.
- **Quick to start.** It keeps a half-size copy of the model, and never analyses a saved voice twice.

<details>
<summary>Does it still sound the same?</summary>

`test_quickvoice.py` checks on a miniature model that it picks exactly the same tokens as OmniVoice. On a real graphics card, rounding makes small differences, as it does between two runs of OmniVoice with different attention routines.

</details>

## Install

You need an NVIDIA graphics card (it works without one, slowly), [uv](https://docs.astral.sh/uv/) and about 10 GB of disk.

```sh
git clone https://github.com/jbowra/quick-voice
cd quick-voice
uv sync
```

The first command you run after this downloads the model (3.3 GB).

## Use

**1. Save a voice, once.** Use 3-20 seconds of clear speech with no music. It must be your own voice, or one whose owner said yes.

```sh
uv run quickvoice add jo clip.wav --text "The exact words in the clip." --permission
```

**2. Make speech.**

```sh
uv run quickvoice say "Most people rest far too little between sets." line.wav
```

**3. Want a choice?** Ask for four takes and keep the best.

```sh
uv run quickvoice say "Most people rest far too little between sets." line.wav --takes 4
```

Long scripts work too: they are split at sentences and joined up.

> [!TIP]
> For more than a line or two, run `uv run quickvoice serve` in another window. The model then stays loaded, and `say` uses it by itself.

### Options

| Option | What it does |
|---|---|
| `--voice jo` | picks the voice; needed once you have more than one, unless `QUICKVOICE_VOICE` names your usual one |
| `--takes 4` | writes `line-1.wav` to `line-4.wav` |
| `--seed 7` | gives a different reading; the same seed gives the same one |
| `--speed 1.1` | makes the speech faster or slower |
| `--steps 16` | is quicker and slightly rougher (normal is 32) |
| `--language fr` | changes the language (normal is `en`) |

## For AI agents

`say` prints the path of each file it wrote, and exits with an error message if something is wrong. `say - out.wav` reads the text from standard input.

With the server running there is also a local web address, which only answers programs on the same computer:

```sh
curl http://localhost:3900/generate -H "Content-Type: application/json" -d '{"voice": "jo", "text": "Hello.", "seed": 1, "takes": 1}' -o hello.wav
```

- **One take:** send `"takes": 1`, as above. It's the quickest.
- **A choice of takes:** leave `takes` out and ask for seeds 1, 2, 3 and 4 in turn. The first request makes all four together, so the rest come back at once.
- **Saved voices:** `GET /health` lists them.

## Test

```sh
uv run python test_quickvoice.py
```

It needs no graphics card, but run `quickvoice say` or `add` once first so the model is there.

## Credits

The model and the method are [OmniVoice](https://github.com/k2-fsa/OmniVoice) by Han Zhu and others at k2-fsa (code under Apache 2.0). Quick Voice rewrites its generation loop, runs its published package for the rest, and is not affiliated with it. Tested on Windows 11 only.
