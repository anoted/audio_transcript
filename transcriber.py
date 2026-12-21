"""Live speech-to-text for your microphone AND computer audio at the same time.

Run:  run.bat (Windows)  or  ./setup.sh then ./run.sh (Linux)   (or: python transcriber.py)
Needs: onnx-asr, faster-whisper, soundcard, pywin32. Runs offline after the first model download.

How sound becomes text:
  1. capture_worker, one thread per source, records the mic and a loopback of what the speakers play.
     It follows device changes (headphones plugged in, new default) and reconnects after errors.
  2. Phraser cuts the audio into phrases at pauses, using Silero VAD to tell speech from noise.
  3. transcribe_worker, one thread with one shared model, turns phrases into timed words, drops [Mic]
     words that are only the speakers heard by the mic, and releases text in the order people spoke.
  4. App adds it to the transcript in paragraphs labeled [Mic] / [PC].
Models:
  - NVIDIA Parakeet TDT (default) via onnx-asr: int8, CPU only, ~12x real time on 2 threads.
  - Whisper via faster-whisper: CPU int8, or GPU only when "Use GPU" is ticked.
The discrete GPU is never touched unless "Use GPU" is ticked, so it can sleep on battery.
New text goes to its own insertion point (after the last transcribed text), so you can edit
anywhere while it runs; tick "Insert at cursor" to have it typed where the cursor is instead.
Save writes <session name>.md under saved_histories/, ready to paste into an LLM. Unsaved text is
also copied to DATA_DIR every few seconds and comes back on the next start after a crash.
"""

import collections
import contextlib
import ctypes
import datetime
import functools
import glob
import heapq
import importlib.util
import itertools
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
from tkinter import messagebox, ttk

import numpy as np
import soundcard as sc

try:
    import pythoncom  # Windows: worker threads need COM initialized for WASAPI
except ImportError:
    pythoncom = None
if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

# A windowed .exe has no console; libraries that print progress bars would crash on None.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

APP_DIR = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
SAVE_DIR = os.path.join(APP_DIR, "saved_histories")
# Settings, the copy of unsaved text and the error log: per user, so they never mix with your transcripts.
DATA_DIR = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share"), "SpeechTranscriber")
# Bundled files live in the PyInstaller temp dir when frozen, next to the script otherwise.
ICON_PATH = os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))), "icon.ico")
SAVE_INSTRUCTION = (
    "Make a Markdown report on what was discussed. What are the next steps?\n"
    "Include a short summary, the key points and decisions, and action items "
    "(with owners and deadlines if mentioned)."
)
# (has [Mic] lines, has [PC] lines) -> who is who. A mic-only transcript is often a talk, not "me".
SPEAKER_NOTES = {
    (True, True): "Lines marked [Mic] are me; lines marked [PC] are the other participants / computer audio.",
    (True, False): "Lines marked [Mic] were recorded with my microphone: me and/or other people in the room.",
    (False, True): "Lines marked [PC] are computer audio: a call, talk or video.",
}

# Language -> [(dropdown label, engine, model id)]. The first entry is the default.
MODELS = {
    "English": [
        ("Parakeet v2 (best)", "parakeet", "nemo-parakeet-tdt-0.6b-v2"),
        ("Whisper tiny.en", "whisper", "tiny.en"),
        ("Whisper base.en", "whisper", "base.en"),
        ("Whisper small.en", "whisper", "small.en"),
    ],
    "Multilingual": [
        ("Parakeet v3 (25 EU langs)", "parakeet", "nemo-parakeet-tdt-0.6b-v3"),
        ("Whisper base", "whisper", "base"),
        ("Whisper small", "whisper", "small"),
        ("Whisper large-v3-turbo", "whisper", "large-v3-turbo"),
    ],
}
DEFAULT_LANGUAGE = "English"

# CPU threads per model: more threads mostly cost power, not latency, at phrase lengths.
PARAKEET_THREADS = 2        # 2 threads were as fast as 4 or 8 in testing
WHISPER_CPU_THREADS = 4

RATE = 16000
WINDOW = 512                # Silero VAD looks at 32 ms at a time
BLOCK = 5 * WINDOW          # 160 ms per captured block
BUFFER_SECONDS = 10         # Windows holds this much for us, so a stall (loading a model takes ~2 s) loses nothing


def windows(seconds):
    return round(seconds * RATE / WINDOW)


SPEECH_ON = 0.5             # speech probability that starts a phrase...
SPEECH_OFF = 0.35           # ...and below which a window counts as a pause
PREROLL = windows(0.4)      # audio kept from before the first speech window
MIN_SPEECH = windows(0.13)  # ignore clicks and blips shorter than this
END_PAUSE = windows(0.6)    # this long a pause ends a phrase
LONG_PHRASE = windows(6)    # after 6 s, a short pause is enough (text shows up sooner)
SHORT_PAUSE = windows(0.3)
MAX_PHRASE = windows(15)    # nonstop speech: cut at the quietest spot...
CUT_SEARCH = windows(4)     # ...of the last 4 s, so that words stay whole

PARAGRAPH_PAUSE = 4         # seconds of silence that start a new paragraph
PARAGRAPH_CHARS = 600       # start a new one at the next sentence end after this many characters
AUTOSAVE_MS = 5000

DEFAULT_DEVICE = ("", "Default device")     # (device id, dropdown label)
# soundcard only reports the hex code of these.
WASAPI_ERRORS = {
    "0x88890004": "disconnected",
    "0x8889000a": "another app has exclusive use of it",
    "0x80070005": "access denied - check the microphone privacy settings in Windows",
    "0x80070490": "no device found",
}


def log_error(error):
    """Append to errors.log: the windowed .exe has no console to print a traceback to."""
    text = "".join(traceback.format_exception(error))
    print(text, file=sys.stderr)
    with contextlib.suppress(OSError):
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(os.path.join(DATA_DIR, "errors.log"), "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n{text}\n")


def write_file(path, text):
    """Write through a temp file, so a crash or a full disk can't destroy the previous version."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def keep_awake(on):
    """Stop Windows from going to sleep during a long recording (the screen may still turn off)."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001 if on else 0x80000000))


@contextlib.contextmanager
def fast_cores():
    """Windows moves programs in the background (this one, behind your meeting) to slow efficiency cores. Text
    then takes 5 times as long without saving energy (measured), so ask for normal cores while transcribing."""
    def set_power_class(control):
        if sys.platform == "win32":  # PROCESS_POWER_THROTTLING_STATE: version, control mask, state mask
            state = (ctypes.c_ulong * 3)(1, control, 0)
            ctypes.windll.kernel32.SetProcessInformation(ctypes.c_void_p(-1), 4, state, ctypes.sizeof(state))

    set_power_class(1)      # never throttle
    try:
        yield
    finally:
        set_power_class(0)  # Windows decides again


# ---------------------------------------------------------------- speech models


def _add_cuda_dll_dirs():
    """faster-whisper (CTranslate2) needs cuBLAS/cuDNN for GPU. Reuse the copies shipped
    with PyTorch or the nvidia-cublas-cu12 / nvidia-cudnn-cu12 wheels, if installed."""
    dirs = []
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec and torch_spec.origin:
        dirs.append(os.path.join(os.path.dirname(torch_spec.origin), "lib"))
    nvidia_spec = importlib.util.find_spec("nvidia")
    if nvidia_spec and nvidia_spec.submodule_search_locations:
        for base in nvidia_spec.submodule_search_locations:
            dirs += glob.glob(os.path.join(base, "*", "bin"))
    dirs = [d for d in dirs if os.path.isdir(d)]
    if dirs:
        os.environ["PATH"] = os.pathsep.join(dirs + [os.environ["PATH"]])


class ParakeetEngine:
    """NVIDIA Parakeet TDT 0.6B through onnx-asr, int8 on the CPU."""

    time_error = 0.0  # seconds by which its word times can be off

    def __init__(self, model_id):
        import onnx_asr
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = PARAKEET_THREADS
        opts.inter_op_num_threads = 1
        # Idle threads sleep instead of spinning: a third less CPU time per phrase, at the same speed.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        # Uses the local cache; downloads (~650 MB) only the first time.
        self.model = onnx_asr.load_model(
            model_id, quantization="int8", providers=["CPUExecutionProvider"], sess_options=opts,
        ).with_timestamps()
        self.device = "cpu"
        self.model.recognize(np.zeros(RATE, dtype=np.float32))  # warm-up

    def transcribe(self, clip, language):
        """-> [(seconds into the clip, word)], each word with the space before it, if any"""
        result = self.model.recognize(clip)
        words = []
        # Joined here because onnx-asr's own text glues symbols to the previous word ("about$12,000").
        for seconds, token in zip(result.timestamps, result.tokens):
            if token.startswith(" ") or not words:
                words.append([seconds, token])
            else:
                words[-1][1] += token
        return [(seconds, word) for seconds, word in words]


class WhisperEngine:
    """Whisper through faster-whisper. CPU int8 unless use_gpu (then CUDA, CPU as fallback)."""

    time_error = 0.7

    def __init__(self, model_id, use_gpu):
        if use_gpu:
            _add_cuda_dll_dirs()
        from faster_whisper import WhisperModel
        from faster_whisper.utils import download_model

        try:
            path = download_model(model_id, local_files_only=True)
            if not os.path.exists(os.path.join(path, "model.bin")):
                raise FileNotFoundError("an earlier download was interrupted")
        except Exception:
            path = download_model(model_id)
        options = ([("cuda", "float16")] if use_gpu else []) + [("cpu", "int8")]
        for device, compute_type in options:
            try:
                model = WhisperModel(path, device=device, compute_type=compute_type,
                                     cpu_threads=WHISPER_CPU_THREADS)
                list(model.transcribe(np.zeros(RATE, dtype=np.float32), beam_size=1)[0])
                self.model, self.device = model, device
                return
            except Exception:
                if device == "cpu":
                    raise

    def transcribe(self, clip, language):
        """-> [(seconds into the clip, word)], each word with the space before it, if any"""
        segments, _ = self.model.transcribe(
            clip, language=language, beam_size=1, vad_filter=True,
            condition_on_previous_text=False,
        )
        words = []
        for s in segments:
            if s.no_speech_prob < 0.6:
                # Real word times would nearly double the work. Spreading the words evenly is close enough.
                pace = (s.end - s.start) / max(len(s.text), 1)
                words += [(s.start + m.start() * pace, m.group()) for m in re.finditer(r"\s*\S+", s.text)]
        return words


# ---------------------------------------------------------------- audio -> phrases


@functools.lru_cache
def vad_session():
    """The Silero VAD model file that ships with faster-whisper (importing the package itself takes ~2 s)."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    folder = importlib.util.find_spec("faster_whisper").submodule_search_locations[0]
    path = glob.glob(os.path.join(folder, "assets", "silero_vad*.onnx"))[0]
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


class SpeechDetector:
    """Silero VAD run as a stream: a speech probability for every 32 ms window (0.3% of a CPU core)."""

    def __init__(self):
        self.session = vad_session()
        self.reset()

    def reset(self):
        self.h = self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)  # each window is seen with the 64 samples before it

    def __call__(self, block):
        rows = block.reshape(-1, WINDOW)
        if not block.any():  # digital silence: nothing is playing
            self.reset()
            return np.zeros(len(rows))
        context = np.concatenate([self.context, rows[:-1, -64:]])
        self.context = rows[-1:, -64:].copy()
        probs, self.h, self.c = self.session.run(
            None, {"input": np.concatenate([context, rows], axis=1), "h": self.h, "c": self.c})
        return probs.ravel()


# Sorts by start time; `order` breaks ties so that audio arrays are never compared.
Phrase = collections.namedtuple("Phrase", "start order source end audio")


class Phraser:
    """Cuts one source's audio into phrases: stretches of speech with a pause around them."""

    def __init__(self):
        self.detector = SpeechDetector()
        self.preroll = collections.deque(maxlen=PREROLL)
        self.start = None                   # when the phrase being spoken started; None = nobody is talking
        self.windows, self.probs = [], []   # that phrase so far, and the speech probability of each window
        self.quiet = 0                      # windows of pause at its end
        self.heard_until = 0.0              # end of the last block

    def feed(self, when, block):
        """Add a block recorded at `when`. -> [(start, end of speech, audio)] of the phrases it completed."""
        done = self.flush() if when - self.heard_until > 1 else []  # the recording was interrupted
        self.heard_until = when + len(block) / RATE
        for i, (window, prob) in enumerate(zip(block.reshape(-1, WINDOW), self.detector(block))):
            if self.start is None:
                self.preroll.append(window)
                if prob >= SPEECH_ON:
                    self.windows = list(self.preroll)
                    self.probs = [0.0] * (len(self.windows) - 1) + [prob]
                    self.start = when + (i + 1 - len(self.windows)) * WINDOW / RATE
                    self.quiet = 0
                    self.preroll.clear()
                continue
            self.windows.append(window)
            self.probs.append(prob)
            self.quiet = self.quiet + 1 if prob < SPEECH_OFF else 0
            size = len(self.windows)
            if self.quiet >= (SHORT_PAUSE if size > LONG_PHRASE else END_PAUSE):
                done += self.cut(size)
            elif size >= MAX_PHRASE:
                loudness = [np.mean(w ** 2) for w in self.windows[-CUT_SEARCH:]]
                quietest = int(np.convolve(loudness, [1, 1, 1], "valid").argmin()) + 1
                done += self.cut(size - CUT_SEARCH + quietest + 1)
        return done

    def cut(self, size):
        """End the phrase after `size` windows; what is left over starts the next one."""
        start, windows_, probs = self.start, self.windows[:size], self.probs[:size]
        self.windows, self.probs = self.windows[size:], self.probs[size:]
        self.start = start + size * WINDOW / RATE if self.windows else None
        speech = [i for i, prob in enumerate(probs) if prob >= SPEECH_ON]
        if len(speech) < MIN_SPEECH:
            return []
        return [(start, start + (speech[-1] + 1) * WINDOW / RATE, np.concatenate(windows_))]

    def flush(self):
        """The recording stops here: end the current phrase, forget the past."""
        done = self.cut(len(self.windows)) if self.windows else []
        self.preroll.clear()
        self.detector.reset()
        return done


# ---------------------------------------------------------------- recording


class Session:
    """What the window, the capture threads and the model thread share during one Start...Stop."""

    def __init__(self, wanted, events):
        self.wanted = wanted            # source -> device id ("" = default) or None (off); may change while running
        self.events = events            # to the window: (kind, source, payload)
        self.stop = threading.Event()
        self.inbox = queue.Queue()      # finished phrases for the model thread
        self.capturing = set(wanted)    # sources whose thread is still running
        self.progress = {}              # source -> (time before which no more phrases can come, when it said so)
        self.order = itertools.count()


def pick_device(source, choice):
    """The device to record right now: the chosen one if it is connected, otherwise the system default."""
    if source == "Mic":
        found, default = sc.all_microphones(), sc.default_microphone
    else:
        found, default = sc.all_speakers(), sc.default_speaker
    device = next((d for d in found if d.id == choice), None) or default()
    if source == "Mic":
        return device
    # A speaker is recorded through its loopback, which has the same id on Windows and id + ".monitor" with
    # PulseAudio. Not looked up by name: a headset's speaker and mic can have the same one.
    for loopback in sc.all_microphones(include_loopback=True):
        if loopback.id in (device.id, f"{device.id}.monitor"):
            return loopback
    raise RuntimeError(f"can't record what {device.name} plays")


def wasapi_packets(recorder):
    """Everything Windows has buffered, as (time of the first sample, samples). Goes through soundcard's
    internals because its record() hides the timestamps - hence the exact version in requirements.txt."""
    from soundcard import mediafoundation as mf

    client = recorder._ppCaptureClient
    data, count, flags, position, clock = map(mf._ffi.new, ("BYTE**", "UINT32*", "DWORD*", "UINT64*", "UINT64*"))
    while recorder._capture_available_frames():
        mf._com.check_error(client[0][0].lpVtbl.GetBuffer(client[0], data, count, flags, position, clock))
        samples = np.frombuffer(mf._ffi.buffer(data[0], count[0] * 4), dtype=np.float32).copy()
        if flags[0] & 2:  # AUDCLNT_BUFFERFLAGS_SILENT
            samples[:] = 0
        recorder._capture_release(count[0])
        yield clock[0] / 1e7, samples  # same clock as time.perf_counter()


def record_blocks(device, stop):
    """Yield (time of the first sample, block) from `device`: mono, 16 kHz, silence filled in."""
    if sys.platform != "win32":
        with device.recorder(samplerate=RATE, channels=1, blocksize=BLOCK) as recorder:
            when = None
            while not stop.is_set():
                block = recorder.record(numframes=BLOCK)[:, 0]
                newest = time.perf_counter() - BLOCK / RATE
                # Count samples, but stay near the clock.
                when = newest if when is None else min(max(when + BLOCK / RATE, newest - 0.5), newest)
                yield when, block
        return

    # soundcard's record() polls ~1000 times a second, and after a stall it returns silence in place of the
    # audio that Windows had buffered. Reading the packets by their timestamps avoids both.
    with device.recorder(samplerate=RATE, channels=1, blocksize=RATE * BUFFER_SECONDS) as recorder:
        parts, end = [], time.perf_counter()    # audio not yielded yet, and when its last sample was recorded
        last_packet, stopping = end, False
        while not stopping:
            stopping = stop.is_set()
            now = time.perf_counter()  # read before the packets, so that a stall in between can't pass for silence
            for start, samples in wasapi_packets(recorder):
                if abs(now - start) > BUFFER_SECONDS + 1:  # some virtual devices don't report the time
                    start = end
                if start - end > 0.03:
                    parts.append(np.zeros(round(min(start - end, 1) * RATE), dtype=np.float32))
                parts.append(samples)
                end = start + len(samples) / RATE
                last_packet = now
            if now - end > 0.3:  # a loopback sends nothing while nothing plays
                if not device.isloopback and now - last_packet > 5:
                    raise RuntimeError("it stopped sending audio")
                parts.append(np.zeros(round(min(now - 0.1 - end, 1) * RATE), dtype=np.float32))
                end = now - 0.1
            if stopping:  # fill up the last block
                missing = -sum(map(len, parts)) % BLOCK
                parts.append(np.zeros(missing, dtype=np.float32))
                end += missing / RATE
            audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            whole = len(audio) // BLOCK * BLOCK
            for i in range(0, whole, BLOCK):
                yield end - (len(audio) - i) / RATE, audio[i:i + BLOCK]
            parts = [audio[whole:]]
            if not whole:
                stop.wait(0.05)


def capture_worker(source, session):
    """Record one source until the session stops, and put its phrases into session.inbox.
    An unplugged device or a new default only interrupts it for a moment; it never ends the session."""
    if pythoncom:
        pythoncom.CoInitializeEx(pythoncom.COINIT_MULTITHREADED)
    phraser = None

    def deliver(phrases):
        for start, end, audio in phrases:
            session.inbox.put(Phrase(start, next(session.order), source, end, audio))

    try:
        phraser = Phraser()
        while not session.stop.is_set():
            choice = session.wanted[source]
            if choice is None:
                session.stop.wait(0.2)
                continue
            try:
                device = pick_device(source, choice)
                check_at = time.perf_counter() + 1
                announced = False       # the window hears about the device once it really delivers
                heard = source == "PC"  # the PC may be silent, but a mic that gives nothing but zeros is muted
                muted_at = check_at + 5
                with contextlib.closing(record_blocks(device, session.stop)) as blocks:
                    for when, block in blocks:
                        deliver(phraser.feed(when, block))
                        # After deliver(): whoever reads this must already find the phrases in the inbox.
                        earliest = phraser.start or phraser.heard_until - PREROLL * WINDOW / RATE
                        session.progress[source] = (earliest, time.perf_counter())
                        level = float(np.sqrt(np.mean(block ** 2)))
                        session.events.put(("level", source, (level, phraser.start is not None)))
                        if not announced or (not heard and level > 0):  # the latter takes back the hint below
                            announced, heard = True, heard or level > 0
                            session.events.put(("device", source, device.name))
                        elif not heard and time.perf_counter() > muted_at:
                            muted_at = float("inf")
                            session.events.put(("problem", source, "no sound at all - is it muted?"))
                        if session.wanted[source] != choice:
                            break
                        if time.perf_counter() > check_at:
                            if pick_device(source, choice).id != device.id:
                                break
                            check_at = time.perf_counter() + 1
            except Exception as e:
                code = re.search(r"0x[0-9a-f]{8}", str(e))
                reason = WASAPI_ERRORS.get(code.group() if code else "", str(e) or type(e).__name__)
                session.events.put(("problem", source, f"{reason} - retrying..."))
                session.stop.wait(1)
            finally:
                deliver(phraser.flush())
                session.progress.pop(source, None)
                session.events.put(("level", source, (0.0, False)))
    except Exception as e:
        log_error(e)
        session.events.put(("error", source, str(e)))
    finally:
        session.capturing.discard(source)
        if pythoncom:
            pythoncom.CoUninitialize()


# ---------------------------------------------------------------- phrases -> text


def drop_echo(mic, pc, echo_known=False, time_error=0.0):
    """Without headphones the mic also hears the speakers. Remove those words: the same words at the same
    time in the PC audio. `mic` and `pc` are [(time, word)]. -> (words to keep, whether there was echo)"""
    def key(word):
        return re.sub(r"\W", "", word).lower()

    matches, following = [], 0  # for each mic word: is it a PC word from the same moment?
    for when, word in mic:
        found = next((i for i in range(following, len(pc))
                      if -0.3 - time_error < when - pc[i][0] < 0.6 + time_error and key(pc[i][1]) == key(word)), None)
        matches.append(found is not None)
        following = following if found is None else found + 1

    keep, suspects, echo = [], [], False

    def settle():
        """Decide about a stretch of suspects. Two people can say a word or two at once, not a whole sentence."""
        nonlocal echo
        hits = sum(match for match, _ in suspects)
        if hits >= max(3, len(suspects) / 2) or (echo_known and hits == len(mic)):
            echo = True
        else:
            keep.extend(word for _, word in suspects)
        suspects.clear()

    for match, run in itertools.groupby(zip(matches, mic), key=lambda pair: pair[0]):
        run = [word for _, word in run]
        # Up to 3 other words while the PC is talking are misheard echo; a longer run is you talking over it.
        misheard = len(run) <= 3 and all(any(abs(when - t) < 0.5 + time_error for t, _ in pc) for when, _ in run)
        if match or misheard:
            suspects += [(match, word) for word in run]
        else:
            settle()
            keep += run
    settle()
    return keep, echo


def transcribe_worker(spec, use_gpu, models, session):
    """Single consumer: transcribes the phrases of all sources and sends their text to the window, in the
    order people started talking. `models` caches the loaded speech model (only one, to keep RAM low)."""
    label, engine, model_id, language = spec
    key = (engine, model_id, use_gpu and engine == "whisper")
    try:
        if models.get("asr", (None,))[0] != key:
            models.pop("asr", None)  # free the previous model before loading the next
            session.events.put(
                ("status", "Model", f"loading {label}... (the first use downloads it) - already recording"))
            with fast_cores():
                asr = ParakeetEngine(model_id) if engine == "parakeet" else WhisperEngine(model_id, use_gpu)
            models["asr"] = (key, asr)
        asr = models["asr"][1]
        extra = " (GPU unavailable)" if use_gpu and asr.device == "cpu" else ""
        session.events.put(("status", "Model", f"{label} on {asr.device.upper()}{extra} - listening"))

        whisper_language = "en" if language == "English" else None  # None = auto-detect
        backlog, held = [], []  # phrases to transcribe / results waiting for someone who spoke earlier
        pc_words = collections.deque(maxlen=500)
        echo_known, failures, busy = False, 0, True
        while busy:
            # These two are read before the inbox is emptied: a phrase that ends in between is then either
            # still announced in `open_since` or already in the inbox, never missed.
            busy = bool(session.capturing)
            now = time.perf_counter()
            open_since = {s: t for s, (t, noted) in list(session.progress.items()) if now - noted < 3}
            with contextlib.suppress(queue.Empty):
                while True:
                    heapq.heappush(backlog, session.inbox.get(block=not backlog, timeout=0.1))
            session.events.put(("backlog", "Model", sum(len(p.audio) for p in backlog) / RATE))

            if backlog:
                phrase = heapq.heappop(backlog)
                try:
                    with fast_cores():
                        words = [(phrase.start + t, w) for t, w in asr.transcribe(phrase.audio, whisper_language)]
                    failures = 0
                except Exception as e:  # skip a bad phrase, but don't go on forever with a broken model
                    failures += 1
                    if failures == 3:
                        raise
                    log_error(e)
                    words = []
                if phrase.source == "PC":
                    pc_words.extend(words)
                heapq.heappush(held, (phrase.start, phrase.order, phrase.source, phrase.end, words))

            while held:
                start, _, source, end, words = held[0]
                # Mic words can only be checked for echo once the PC audio up to the same moment is done.
                until = start if source == "PC" else end if echo_known else start + 0.5
                if (any(t < until for s, t in open_since.items() if s != source)
                        or any(p.start < until for p in backlog if p.source != source)):
                    break
                heapq.heappop(held)
                if source == "Mic":
                    words, found = drop_echo(words, list(pc_words), echo_known, asr.time_error)
                    echo_known = echo_known or found
                if words:
                    session.events.put(("text", source, (start, end, "".join(w for _, w in words).strip())))
            busy = busy or bool(backlog or held)
    except Exception as e:
        log_error(e)
        session.events.put(("error", "Model", str(e)))
    finally:
        session.stop.set()
        session.events.put(("stopped", "Model", None))


# ---------------------------------------------------------------- window


def claim_recovery_file():
    """-> (path for the copy of unsaved text, lock to hold on to). Every running copy of the app gets its
    own file; one left behind by a crash is taken first."""
    os.makedirs(DATA_DIR, exist_ok=True)
    paths = [os.path.join(DATA_DIR, f"unsaved-{n}.json") for n in range(1, 10)]
    for path in sorted(paths, key=lambda p: not os.path.exists(p)):
        lock = open(path + ".lock", "w")
        try:
            if sys.platform == "win32":
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return path, lock
        except OSError:
            lock.close()
    raise OSError("too many copies are running")


class App:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.session = None         # the running Session, None when stopped
        self.models = {}
        self.wanted = {}            # shared with the running session, see Session
        self.chosen = {"Mic": DEFAULT_DEVICE, "PC": DEFAULT_DEVICE}
        self.devices = {}           # source -> [(id, name)] as listed in its dropdown
        self.talking = set()
        self.problems = {}          # source -> why it isn't being recorded right now
        self.behind = 0.0           # seconds of audio waiting for the model
        self.failed = self.closing = False
        self.last_source, self.last_end = None, 0.0
        self.saved_path = None      # file this session last saved to (safe to overwrite)

        root.title("Speech Transcriber")
        self.scale = root.winfo_fpixels("1i") / 96
        root.geometry(f"{self.px(860)}x{self.px(600)}")
        root.minsize(self.px(640), self.px(320))
        root.report_callback_exception = lambda kind, error, trace: self.show_error(error)
        try:
            root.iconbitmap(default=ICON_PATH)
        except tk.TclError:
            pass  # .ico unsupported (non-Windows) or missing: keep the default icon

        self.build_controls()
        self.build_transcript()
        self.load_settings()
        self.restore_unsaved()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.poll_events()
        root.after(AUTOSAVE_MS, self.autosave)

    def px(self, size):
        """Pixels on this display for `size` pixels at 100% scaling."""
        return round(size * self.scale)

    def build_controls(self):
        bar = ttk.Frame(self.root, padding=(self.px(8), self.px(8), self.px(8), 0))
        bar.pack(fill="x")
        sources = ttk.Frame(bar)
        sources.pack(fill="x")
        for wheel in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.root.unbind_class("TCombobox", wheel)  # scrolling past a dropdown would switch the device
        self.source_on, self.boxes, self.meters, self.notes = {}, {}, {}, {}
        for row, (source, label) in enumerate((("Mic", "Mic:"), ("PC", "Computer audio:"))):
            self.source_on[source] = tk.BooleanVar(value=True)
            ttk.Checkbutton(sources, text=label, variable=self.source_on[source],
                            command=self.update_wanted).grid(row=row, column=0, sticky="w")
            box = ttk.Combobox(sources, state="readonly", width=40,
                               postcommand=lambda s=source: self.refresh_devices(s))
            box.bind("<<ComboboxSelected>>", lambda e, s=source: self.on_device(s))
            box.grid(row=row, column=1, padx=(self.px(4), self.px(8)), pady=self.px(2))
            meter = tk.Canvas(sources, width=self.px(80), height=self.px(8),
                              highlightthickness=0, background="#dcdcdc")
            meter.create_rectangle(0, 0, 0, 0, width=0, tags="level")
            meter.grid(row=row, column=2)
            note = ttk.Label(sources, foreground="gray")
            note.grid(row=row, column=3, sticky="w", padx=self.px(8))
            self.boxes[source], self.meters[source], self.notes[source] = box, meter, note
            self.refresh_devices(source)
        sources.columnconfigure(3, weight=1)
        self.toggle_btn = ttk.Button(sources, text="Start", command=self.toggle, width=12)
        self.toggle_btn.grid(row=0, column=4, rowspan=2, sticky="ns", pady=self.px(2))

        model_row = ttk.Frame(bar, padding=(0, self.px(6), 0, 0))
        model_row.pack(fill="x")
        ttk.Label(model_row, text="Language:").pack(side="left")
        self.language_box = ttk.Combobox(model_row, values=list(MODELS), state="readonly", width=12)
        self.language_box.set(DEFAULT_LANGUAGE)
        self.language_box.pack(side="left", padx=(self.px(4), self.px(10)))
        self.language_box.bind("<<ComboboxSelected>>", lambda e: self.on_language())
        ttk.Label(model_row, text="Model:").pack(side="left")
        self.model_box = ttk.Combobox(model_row, state="readonly", width=24)
        self.model_box.pack(side="left", padx=(self.px(4), self.px(10)))
        self.model_box.bind("<<ComboboxSelected>>", lambda e: self.on_model())
        self.use_gpu = tk.BooleanVar(value=False)
        self.gpu_check = ttk.Checkbutton(model_row, text="Use GPU (Whisper only)", variable=self.use_gpu)
        self.gpu_check.pack(side="left")
        self.on_language()

        session_row = ttk.Frame(bar, padding=(0, self.px(6), 0, 0))
        session_row.pack(fill="x")
        ttk.Label(session_row, text="Session:").pack(side="left")
        self.auto_name = self.default_session_name()
        self.session_var = tk.StringVar(value=self.auto_name)
        name_entry = ttk.Entry(session_row, textvariable=self.session_var)
        buttons = ttk.Frame(session_row)
        buttons.pack(side="right")  # first, so that a narrow window shortens the name instead of hiding buttons
        name_entry.pack(side="left", fill="x", expand=True, padx=(self.px(4), self.px(8)))
        for text, command in (("Save", self.save), ("Copy All", self.copy_all),
                              ("Clear", self.clear), ("Open Folder", self.open_folder)):
            ttk.Button(buttons, text=text, command=command).pack(side="left", padx=(0, self.px(4)))
        # Off (default): new text continues after the last transcribed text, wherever you edit.
        self.at_cursor = tk.BooleanVar(value=False)
        self.timestamps = tk.BooleanVar(value=True)
        for text, variable in (("Insert at cursor", self.at_cursor), ("Times", self.timestamps)):
            ttk.Checkbutton(buttons, text=text, variable=variable).pack(side="left", padx=(self.px(6), 0))
        for keys in ("<Control-s>", "<Control-S>"):  # the second one is for Caps Lock
            self.root.bind(keys, lambda e: self.save())

    def build_transcript(self):
        frame = ttk.Frame(self.root, padding=(self.px(8), self.px(8), self.px(8), 0))
        frame.pack(fill="both", expand=True)
        # height=1: fill what's left instead of requesting 24 lines, which pushes the status lines off.
        self.text = tk.Text(frame, wrap="word", font=("Segoe UI", 12), undo=True, height=1,
                            spacing3=self.px(4), padx=self.px(4))
        scroll = ttk.Scrollbar(frame, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        # Where the next transcribed text goes. Left gravity: anything you type right at this
        # spot lands after it, so your notes never get split by or mixed into new transcript.
        self.text.mark_set("transcript", "end-1c")
        self.text.mark_gravity("transcript", "left")

        self.status = ttk.Label(self.root, text="Idle", relief="sunken", padding=(self.px(8), self.px(2)))
        self.status.pack(fill="x", side="bottom")
        self.activity = ttk.Label(self.root, foreground="gray", padding=(self.px(8), self.px(4)))
        self.activity.pack(fill="x", side="bottom")

    # -- settings and unsaved text

    def settings_path(self):
        return os.path.join(DATA_DIR, "settings.json")

    def load_settings(self):
        """Bring back the choices from last time. Anything missing or outdated keeps its default."""
        try:
            with open(self.settings_path(), encoding="utf-8") as f:
                saved = json.load(f)
            for source in self.chosen:
                device_id, name = map(str, saved["devices"][source])
                self.chosen[source] = (device_id, name)
                self.source_on[source].set(saved["sources"][source])
                self.refresh_devices(source)
            for name in ("at_cursor", "timestamps"):
                getattr(self, name).set(saved[name])
            if saved["language"] in MODELS:
                self.language_box.set(saved["language"])
                self.on_language()
                if saved["model"] in self.model_box["values"]:
                    self.model_box.set(saved["model"])
                    self.on_model()
        except (OSError, ValueError, LookupError, TypeError, tk.TclError):
            pass
        self.update_wanted()

    def save_settings(self):
        settings = {
            "devices": self.chosen,
            "sources": {source: on.get() for source, on in self.source_on.items()},
            "language": self.language_box.get(), "model": self.model_box.get(),
            "at_cursor": self.at_cursor.get(), "timestamps": self.timestamps.get(),
            # Not "Use GPU": every start is on the CPU, so a forgotten tick can't drain the battery.
        }
        with contextlib.suppress(OSError):
            write_file(self.settings_path(), json.dumps(settings, indent=1))

    def transcript(self):
        return self.text.get("1.0", "end-1c")

    def is_unsaved(self):
        return bool(self.text.edit_modified() and self.transcript().strip())

    def restore_unsaved(self):
        """Bring back text from a run that ended without saving or closing (crash, shutdown)."""
        self.recovery_path = self.recovery_lock = self.recovered = None
        try:
            self.recovery_path, self.recovery_lock = claim_recovery_file()
            with open(self.recovery_path, encoding="utf-8") as f:
                saved = json.load(f)
            self.text.insert("1.0", saved["text"])
            self.session_var.set(saved["session"])
        except (OSError, ValueError, LookupError, TypeError):
            return
        self.text.mark_set("transcript", "end-1c")
        self.text.edit_reset()
        self.set_status("Restored the unsaved transcript from last time")

    def autosave(self):
        """Copy unsaved text to the recovery file, so a crash loses at most a few seconds."""
        self.root.after(AUTOSAVE_MS, self.autosave)
        if not self.recovery_path:
            return
        current = (self.session_var.get(), self.transcript()) if self.is_unsaved() else None
        if current != self.recovered:
            with contextlib.suppress(OSError):
                if current:
                    write_file(self.recovery_path, json.dumps({"session": current[0], "text": current[1]}))
                else:
                    os.remove(self.recovery_path)
            self.recovered = current

    # -- choosing devices and models

    def refresh_devices(self, source):
        """List what is connected now. A chosen device that is unplugged stays in the list."""
        try:
            found = [(d.id, d.name) for d in (sc.all_microphones() if source == "Mic" else sc.all_speakers())]
        except Exception as e:
            log_error(e)
            found = []
        ids = [""] + [device_id for device_id, _ in found]
        names = [DEFAULT_DEVICE[1]] + [name for _, name in found]
        chosen_id, chosen_name = self.chosen[source]
        if chosen_id not in ids:
            ids.append(chosen_id)
            names.append(f"{chosen_name} (not connected)")
        self.devices[source] = list(zip(ids, names))
        self.boxes[source].config(values=names)
        self.boxes[source].current(ids.index(chosen_id))

    def on_device(self, source):
        device_id, name = self.devices[source][self.boxes[source].current()]
        self.chosen[source] = (device_id, name.removesuffix(" (not connected)"))
        self.update_wanted()

    def update_wanted(self):
        """Tell the capture threads what to record. Works while running, too."""
        for source, on in self.source_on.items():
            self.wanted[source] = self.chosen[source][0] if on.get() else None
            if not on.get():
                self.problems.pop(source, None)
                self.notes[source].config(text="")

    def selected_model(self):
        """-> (label, engine, model id, language) for the current dropdowns."""
        language = self.language_box.get()
        label, engine, model_id = MODELS[language][max(self.model_box.current(), 0)]
        return label, engine, model_id, language

    def on_language(self):
        self.model_box.config(values=[m[0] for m in MODELS[self.language_box.get()]])
        self.model_box.current(0)
        self.on_model()

    def on_model(self):
        # Parakeet is CPU-only by design; the GPU box only applies to Whisper.
        is_whisper = self.selected_model()[1] == "whisper"
        self.gpu_check.config(state="normal" if is_whisper and not self.session else "disabled")

    # -- start, stop, and news from the threads

    def toggle(self):
        if self.session:
            self.stop()
            return
        if not any(on.get() for on in self.source_on.values()):
            self.set_status("Select at least one source")
            return
        if self.session_var.get() == self.auto_name and not self.transcript().strip():
            self.auto_name = self.default_session_name()  # the window may have been open for hours
            self.session_var.set(self.auto_name)
        self.save_settings()
        self.failed = False
        self.wall_clock = time.time() - time.perf_counter()
        self.session = Session(self.wanted, self.events)
        spec = self.selected_model()
        use_gpu = self.use_gpu.get() and spec[1] == "whisper"
        threading.Thread(target=transcribe_worker, args=(spec, use_gpu, self.models, self.session),
                         daemon=True).start()
        for source in self.wanted:
            threading.Thread(target=capture_worker, args=(source, self.session), daemon=True).start()
        self.toggle_btn.config(text="Stop")
        self.set_model_controls(enabled=False)
        keep_awake(True)

    def stop(self):
        self.session.stop.set()
        self.toggle_btn.config(state="disabled")
        self.set_status("Stopping... (finishing what was said)")

    def set_model_controls(self, enabled):
        for box in (self.language_box, self.model_box):
            box.config(state="readonly" if enabled else "disabled")
        self.on_model()

    def poll_events(self):
        self.root.after(50, self.poll_events)
        for _ in range(self.events.qsize()):
            try:
                self.handle(*self.events.get_nowait())
            except Exception as e:  # one bad event must not hold up the rest
                self.show_error(e)

    def handle(self, kind, source, payload):
        if not self.session:
            return  # a last sign of life from a session that already ended with an error
        if kind == "level":
            level, talking = payload
            (self.talking.add if talking else self.talking.discard)(source)
            self.draw_level(source, level, talking)
        elif kind == "backlog":
            self.behind = payload
        elif kind == "text":
            self.append(source, *payload)
        elif kind == "device":  # say which one, unless the dropdown already does
            self.problems.pop(source, None)
            self.notes[source].config(text="" if payload == self.chosen[source][1] else payload)
        elif kind == "problem":
            self.problems[source] = payload
        elif kind == "status" and not self.failed:
            self.set_status(payload)
        elif kind == "error":
            self.failed = True
            self.set_status(f"{source} error: {payload}", error=True)
        elif kind == "stopped":
            self.session = None
            self.talking.clear()
            self.problems.clear()
            self.behind = 0.0
            keep_awake(False)
            for name in self.notes:
                self.notes[name].config(text="")
                self.draw_level(name, 0.0, False)
            self.toggle_btn.config(text="Start", state="normal")
            self.set_model_controls(enabled=True)
            if not self.failed:
                self.set_status("Idle")
            if self.closing:
                self.root.after_idle(self.finish_close)
        problems = [f"[{s}] {text}" for s, text in self.problems.items()]
        activity = problems + [f"[{s}] hearing speech..." for s in self.wanted if s in self.talking]
        if self.behind:
            activity.append("transcribing..." + (f" ({self.behind:.0f} s behind)" if self.behind > 15 else ""))
        self.activity.config(text="   ".join(activity), foreground="#b00020" if problems else "gray")

    def draw_level(self, source, level, talking):
        """A bar from -60 dB to 0 dB, green while speech is detected."""
        share = min(max(1 + np.log10(max(level, 1e-9)) / 3, 0), 1)
        meter = self.meters[source]
        meter.coords("level", 0, 0, share * self.px(80), self.px(8))
        meter.itemconfig("level", fill="#2e9e4f" if talking else "#8a8a8a")

    def set_status(self, text, error=False):
        self.status.config(text=text, foreground="#b00020" if error else "")

    def show_error(self, error):
        log_error(error)
        self.set_status(f"Error: {error}", error=True)

    def append(self, source, start, end, text):
        """Insert at the transcript mark (default) or the cursor, without moving the cursor
        or scrolling away from what you are editing."""
        at = self.text.index("insert" if self.at_cursor.get() else "transcript")
        before = self.text.get(f"{at} linestart", at)  # what's already on that line
        sentence_ended = before.rstrip()[-1:] in tuple(".?!\u3002\uff1f\uff01")
        if (source == self.last_source and before.strip() and start - self.last_end < PARAGRAPH_PAUSE
                and len(before) < PARAGRAPH_CHARS * (1 if sentence_ended else 2)):
            chunk = " " + text  # same source keeps going on the same line
        else:
            spoken_at = datetime.datetime.fromtimestamp(start + self.wall_clock)
            stamp = f"{spoken_at:%H:%M:%S} " if self.timestamps.get() else ""
            chunk = ("\n" if before else "") + f"{stamp}[{source}] {text}"
        # Your own text right after this spot: keep it on its own line.
        tail = "\n" if self.text.get(at, f"{at} lineend").strip() else ""
        follow = self.text.yview()[1] >= 0.999 or self.at_cursor.get()  # was the view at the bottom?
        self.text.edit_separator()  # keep transcript inserts out of your own undo steps
        self.text.insert(at, chunk + tail)
        self.text.edit_separator()
        self.text.mark_set("transcript", f"{at}+{len(chunk)}c")  # right after the new words
        if follow:
            self.text.see("transcript")
        self.last_source, self.last_end = source, end

    # -- the buttons

    def copy_all(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.report_markdown())
        self.set_status("Instruction + transcript copied to clipboard")

    @staticmethod
    def default_session_name():
        return datetime.datetime.now().strftime("session_%Y-%m-%d_%H%M")

    def save(self):
        """Write the report to saved_histories/<session>.md. -> whether it was written"""
        title = self.session_var.get().strip()
        if not title:
            title = self.default_session_name()
            self.session_var.set(title)
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title).strip(" .") or self.default_session_name()
        path = os.path.join(SAVE_DIR, name + ".md")
        if (os.path.exists(path) and path != self.saved_path and not messagebox.askyesno(
                "Overwrite?", f"'{name}.md' already exists in saved_histories. Overwrite it?")):
            return False

        saved_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        try:
            write_file(path, f"# {title}\n\nSaved: {saved_at}\n\n{self.report_markdown()}")
        except OSError as e:
            messagebox.showerror("Save", f"Couldn't save {path}:\n{e}")
            return False
        self.saved_path = path
        self.text.edit_modified(False)
        self.set_status(f"Saved to {path}")
        return True

    def open_folder(self):
        os.makedirs(SAVE_DIR, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(SAVE_DIR)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", SAVE_DIR])
        except OSError as e:
            messagebox.showerror("Open Folder", f"Couldn't open {SAVE_DIR}:\n{e}")

    def report_markdown(self):
        """Instruction + raw transcript, ready to paste into an LLM."""
        transcript = self.transcript().strip()
        note = SPEAKER_NOTES.get(("[Mic]" in transcript, "[PC]" in transcript), "")
        return f"## Instruction:\n\n{SAVE_INSTRUCTION}\n{note}\n\n## RAW:\n\n{transcript}\n"

    def clear(self):
        if self.is_unsaved() and not messagebox.askyesno(
                "Clear?", "This transcript has not been saved. Clear it anyway?", icon="warning"):
            return
        self.text.delete("1.0", "end")
        self.text.mark_set("transcript", "end-1c")
        self.last_source = None
        self.saved_path = None  # new session: don't silently overwrite the previous file
        self.auto_name = self.default_session_name()
        self.session_var.set(self.auto_name)

    def on_close(self):
        if self.session and not self.closing:
            self.closing = True
            self.stop()
            self.set_status("Finishing what was said... (close again to skip that)")
        else:
            self.finish_close()

    def finish_close(self):
        self.closing = False  # the session may end while the question is open: don't ask it twice
        if self.is_unsaved():
            answer = messagebox.askyesnocancel("Save?", "Save the transcript before closing?")
            if answer is None or (answer and not self.save()):
                return
        self.save_settings()
        if self.recovery_path:  # saved or discarded: nothing left to restore
            with contextlib.suppress(OSError):
                os.remove(self.recovery_path)
        self.root.destroy()


if __name__ == "__main__":
    if sys.platform == "win32":  # draw at the display's real resolution instead of being stretched (blurry)
        with contextlib.suppress(AttributeError, OSError):
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    App(root)
    root.mainloop()
