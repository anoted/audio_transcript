# Speech Transcriber

Offline live transcription of mic + PC audio. You're `[Mic]`, the call is `[PC]`;
save as Markdown for an LLM to summarize.

![Speech Transcriber screenshot](docs/screenshot.png)

**Overview page:** https://anoted.github.io/audio_transcript/

## Features

- Transcribes the mic and the computer audio (a WASAPI loopback of your speakers or headphones)
  simultaneously
- **Follows your devices:** plug in headphones or change the Windows default and it switches along;
  after a disconnect it reconnects, and trouble with one source never stops the other. You can also
  pick a fixed mic and output, and switch each source on or off while it runs
- **No double text without headphones:** words the mic only picked up from the speakers are left out
  of `[Mic]`
- A level bar per source shows that it is being heard (green = speech). If the computer audio bar
  stays empty during a call, pick the output that your call app uses
- Runs locally — no audio leaves your machine
- **Battery friendly:** everything runs on the CPU with a few threads; the GPU is never touched
  unless you tick **Use GPU** (Whisper only)
- **Language → Model** dropdowns:

  | Language | Models | Notes |
  |---|---|---|
  | English (default) | **Parakeet v2** (default), Whisper `tiny.en` / `base.en` / `small.en` | Parakeet is more accurate than Whisper large-v3 and runs ~12× real time on 2 CPU threads |
  | Multilingual | **Parakeet v3** (25 European languages), Whisper `base` / `small` / `large-v3-turbo` | Language is auto-detected; Whisper covers ~100 languages |

  Parakeet ([NVIDIA](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)) runs as int8 ONNX via
  [onnx-asr](https://github.com/istupakov/onnx-asr); Whisper via
  [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
- **Edit while it listens:** new text continues right after the last transcribed text, wherever
  your cursor is, and the view only auto-scrolls when you're already at the bottom. Tick
  **Insert at cursor** to have it typed at the cursor instead. Paragraphs start with the time
  they were spoken; untick **Times** to leave that out.
- **Save** (Ctrl+S) writes `saved_histories/<session>.md`; **Copy All** puts the same text on the clipboard; **Open Folder** opens `saved_histories/` in your file manager
- **Crash safe:** unsaved text is backed up every 5 seconds and comes back after a crash, and closing
  the window offers to save
- The saved file starts with an instruction block asking an LLM for a summary, key decisions and next steps
- Remembers your devices, language and model (but not **Use GPU**, so a forgotten tick can't drain
  the battery)

## How it works

```mermaid
flowchart LR
    mic["🎤 Microphone"] --> capMic["Capture thread<br/>(Mic)"]
    spk["🔊 Speaker loopback"] --> capPc["Capture thread<br/>(PC)"]
    capMic -- "phrase" --> q[["Phrase queue"]]
    capPc -- "phrase" --> q
    q --> asr["Parakeet or Whisper<br/>(one shared model, CPU)"]
    asr -- "timed words" --> order["Drop echo,<br/>sort by start time"]
    order --> ui["Transcript window<br/>[Mic] … / [PC] …"]
    ui -- "Save / Copy All" --> md["saved_histories/#lt;session#gt;.md"]
```

Each capture thread cuts its audio into phrases like this:

```mermaid
flowchart TD
    listen["Listening<br/>(Silero VAD)"] -- "speech" --> phrase["Recording phrase<br/>(with 0.4 s pre-roll)"]
    phrase -- "0.6 s pause<br/>or 15 s max" --> check{"≥ 0.13 s<br/>of speech?"}
    check -- "yes" --> queue[["Phrase queue"]]
    check -- "no, drop" --> listen
```

1. Each source is recorded at 16 kHz on its own thread, which checks once a second whether the
   device it should record has changed. Windows buffers up to 10 s, so nothing is lost while the
   model loads.
2. A tiny speech detector (Silero VAD, 0.3% of a CPU core) tells speech from noise. It works from the
   first moment, for quiet voices, and with a fan running. Speech starts a phrase; a 0.6 s pause ends
   it. After 6 s a 0.3 s pause is enough, and nonstop speech is cut after 15 s at the quietest spot,
   so words stay whole.
3. Finished phrases go into one shared queue and a single speech model turns them into words with
   times. Parakeet takes 0.2 to 1 second for that, depending on the length of the phrase.
4. Without headphones the mic hears the speakers, too. A `[Mic]` word is dropped if the same word was
   said at the same moment in the PC audio; what you say yourself stays. (Talking over someone on
   speakers is still harder to recognize, so headphones give the best result.)
5. Text lands in the window in the order people started talking, tagged with its source. The line
   under the transcript shows what's happening live (`hearing speech…`, `transcribing…`, how far
   behind it is if the model can't keep up) and why a source can't be recorded; the status bar below
   it shows the model state and any errors.

## Install and run

The first run downloads the selected speech model (into `~/.cache/huggingface`; Parakeet is
~650 MB); after that it works offline.

**Windows: download the exe (no Python needed)**

Grab `transcriber.exe` (about 100 MB) from the [latest release](https://github.com/anoted/audio_transcript/releases/latest)
and run it. Transcripts are saved to `saved_histories\` next to the exe.

**Windows: from source** (Python 3.10+)

```bat
run.bat             & rem add --gpu to also install the CUDA libraries for "Use GPU"
```

The first run creates `.build-venv` and installs `requirements.txt` into it; later runs
reinstall only when a requirements file changed.

Build your own `dist\transcriber.exe` with `build.bat`. The tests need no microphone or model download:

```bat
.build-venv\Scripts\python -m unittest discover tests
```

**Linux** (`setup.sh` and `run.sh` are for Linux only)

```bash
./setup.sh          # add --gpu to also install the CUDA libraries
./run.sh
```

> Computer-audio capture relies on loopback recording, which works out of the box with
> WASAPI on Windows and PulseAudio/PipeWire monitor sources on Linux.

Settings, the backup of unsaved text and `errors.log` are in `%LOCALAPPDATA%\SpeechTranscriber`
(Linux: `~/.local/share/SpeechTranscriber`).

### Power and GPU

Parakeet (2 threads) and Whisper (4 threads, int8) run on the CPU by default, so a laptop's
discrete GPU can stay asleep on battery (measured with an RTX 4070: powered off all the time).
Parakeet is more accurate than any Whisper size listed here and also needs the least energy. For an
8 s phrase on an i9-14900HX:

| Model | Time | CPU time | Energy |
|---|---|---|---|
| **Parakeet v2** | 0.6 s | 1.0 s | ~14 J |
| Whisper `base.en` | 0.5 s | 1.9 s | ~20 J |
| Whisper `small.en` | 1.4 s | 5.4 s | ~48 J |

Listening while nobody talks takes 2% of one core. Windows moves programs in the background to its
slow efficiency cores, where a phrase takes up to 5 times as long without saving energy. So the app
asks for the fast cores, but only while it transcribes.

While it records, the app keeps the PC from going to sleep by itself, so press **Stop** when you're
done.

**Use GPU** (Whisper only) needs CUDA 12 cuBLAS and cuDNN 9, from `run.bat --gpu` /
`./setup.sh --gpu` (`requirements-gpu.txt`). The exe doesn't bundle them, so it needs those DLLs
on `PATH`. If the GPU can't be used, the app runs on CPU and the status bar says `GPU unavailable`.
The box is unticked again at every start.

## Saved file format

```markdown
# weekly_sync_2026-09-30

Saved: 2026-09-30 15:00

## Instruction:

Make a Markdown report on what was discussed. What are the next steps? ...

## RAW:

15:00:12 [PC] Okay, looks like everyone's here. Let's start with the release timeline.
15:00:18 [Mic] Sure. The build is green and I pushed the installer this morning.
```

## License

[MIT](LICENSE)
