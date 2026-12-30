# Quick Voice

A small, fast voice generator that runs on your own computer. Give it text, get back a WAV in a voice you saved. Made for video voiceovers, and simple enough for an AI agent to use from the command line.

One Python file, no app, no account, nothing sent anywhere. It runs [OmniVoice](https://github.com/k2-fsa/OmniVoice) with a faster inner loop. On an RTX 3070 under Windows, a 3-second take needs about 0.9 seconds when four are made together, against 2.4 with OmniVoice's own loop:

- **Several takes at once.** Good voiceovers come from choosing between takes, so four are made together, side by side.
- **No wasted work.** OmniVoice pads nearly half of every step with blanks. Quick Voice doesn't, and `test_quickvoice.py` checks on a miniature model that it still picks exactly the same tokens. On a real graphics card, rounding makes small differences, as it does between two runs of OmniVoice with different attention routines.
- **Quick to start.** It keeps a half-size copy of the model, and a saved voice is never analysed twice.

> **Non-commercial use only.** This code is Apache 2.0, but the OmniVoice model it downloads is licensed for non-commercial use, and its audio part has [its own terms](https://huggingface.co/k2-fsa/OmniVoice/tree/main/audio_tokenizer). That rules out monetised videos and client work.

## Install

You need an NVIDIA graphics card (it works without one, slowly), [uv](https://docs.astral.sh/uv/) and about 10 GB of disk.

```
git clone https://github.com/jbowra/quick-voice
cd quick-voice
uv sync
```

## Use

Save a voice once, from 3-20 seconds of clear speech with no music. Only use your own voice, or one whose owner said yes.

```
uv run quickvoice add jo clip.wav --text "The exact words in the clip." --permission
```

Then make speech:

```
uv run quickvoice say "Most people rest far too little between sets." line.wav
uv run quickvoice say "Most people rest far too little between sets." line.wav --takes 4
```

The first command you run downloads the model (3.3 GB). For more than a line or two, run `uv run quickvoice serve` in another window: the model then stays loaded and `say` uses it by itself.

| Option | |
|---|---|
| `--voice jo` | needed once you have more than one voice, unless `QUICKVOICE_VOICE` names your usual one |
| `--takes 4` | writes `line-1.wav` to `line-4.wav` |
| `--seed 7` | a different reading; the same seed gives the same one |
| `--speed 1.1` | faster or slower speech |
| `--steps 16` | quicker, slightly rougher (normal is 32) |
| `--language fr` | normal is `en` |

Long scripts work too: they are split at sentences and joined up.

## For AI agents

`say` prints the path of each file it wrote and exits with an error message if something is wrong. `say - out.wav` reads the text from standard input. With the server running there is also a local web address:

```
curl http://localhost:3900/generate -H "Content-Type: application/json" -d '{"voice": "jo", "text": "Hello.", "seed": 1, "takes": 1}' -o hello.wav
```

`GET /health` lists the saved voices. To choose between takes, ask for seeds 1, 2, 3 and 4 in turn: the first request makes all four together, so the rest come back at once. If you only want one, add `"takes": 1`, which is quicker. The server only answers programs on the same computer.

## Test

`uv run python test_quickvoice.py` needs no graphics card, but run `quickvoice say` or `add` once first so the model is there.

## Credits

The model and the method are [OmniVoice](https://github.com/k2-fsa/OmniVoice) by Han Zhu and others at k2-fsa (code under Apache 2.0). Quick Voice rewrites its generation loop, runs its published package for the rest, and is not affiliated with it. Tested on Windows 11 only.
