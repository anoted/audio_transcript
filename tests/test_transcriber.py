"""Tests for everything around the speech model. They need no microphone, speakers or model download.

Run from the project folder:  .build-venv\\Scripts\\python -m unittest discover tests
"""

import contextlib
import ctypes
import json
import os
import queue
import sys
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import transcriber as T  # noqa: E402


def talk(seconds, level=0.1):
    return np.full(round(seconds * T.RATE / T.WINDOW) * T.WINDOW, level, dtype=np.float32)


def pause(seconds):
    return talk(seconds, 0.0)


def blocks(*parts):
    """[(time, block)] for these stretches of audio, starting at second 100."""
    audio = np.concatenate(parts)
    audio = np.pad(audio, (0, -len(audio) % T.BLOCK))
    return [(100 + i / T.RATE, audio[i:i + T.BLOCK]) for i in range(0, len(audio), T.BLOCK)]


class LoudIsSpeech:
    """Stands in for Silero VAD: loud windows are speech."""

    def __call__(self, block):
        return (np.abs(block.reshape(-1, T.WINDOW)).max(axis=1) > 0.05).astype(float)

    def reset(self):
        pass


class Device:
    isloopback = False

    def __init__(self, device_id, name=None):
        self.id, self.name = device_id, name or device_id


def words(text, start=0.0, step=0.4):
    return [(start + i * step, " " + word) for i, word in enumerate(text.split())]


def run_worker(session, engine, models_key=("parakeet", "fake", False)):
    spec = ("Fake", "parakeet", "fake", "English")
    thread = threading.Thread(target=T.transcribe_worker, daemon=True,
                              args=(spec, False, {"asr": (models_key, engine)}, session))
    thread.start()
    return thread


def events(session, kind):
    return [(source, payload) for k, source, payload in list(session.events.queue) if k == kind]


class PhraserTest(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(T, "SpeechDetector", LoudIsSpeech)
        patch.start()
        self.addCleanup(patch.stop)

    def cut(self, *parts):
        phraser, done = T.Phraser(), []
        for when, block in blocks(*parts):
            done += phraser.feed(when, block)
        return done + phraser.flush()

    def test_a_pause_ends_a_phrase(self):
        phrases = self.cut(pause(1), talk(2), pause(1), talk(1), pause(1))
        self.assertEqual(len(phrases), 2)
        start, end, _ = phrases[0]
        self.assertAlmostEqual(start, 101 - 0.4, delta=0.1)  # includes the preroll
        self.assertAlmostEqual(end, 103, delta=0.1)

    def test_speech_is_heard_from_the_very_first_block(self):
        # The old noise-floor detector took the first block for background noise and stayed deaf.
        phrases = self.cut(talk(3), pause(1))
        self.assertEqual(len(phrases), 1)
        self.assertGreaterEqual(len(phrases[0][2]), 3 * T.RATE - T.WINDOW)

    def test_clicks_are_ignored(self):
        self.assertEqual(self.cut(pause(1), talk(0.064), pause(1)), [])

    def test_nonstop_speech_is_cut_at_the_quietest_spot_and_nothing_is_lost(self):
        audio = np.concatenate([talk(13), talk(0.2, 0.06), talk(9)])
        phrases = self.cut(audio, pause(1))
        self.assertEqual(len(phrases), 2)
        self.assertAlmostEqual(len(phrases[0][2]) / T.RATE, 13.1, delta=0.1)
        joined = np.concatenate([p[2] for p in phrases])
        np.testing.assert_array_equal(joined[:len(audio)], audio)

    def test_an_interrupted_recording_ends_the_phrase(self):
        phraser = T.Phraser()
        for when, block in blocks(talk(2)):
            self.assertEqual(phraser.feed(when, block), [])
        self.assertEqual(len(phraser.feed(200.0, talk(0.16))), 1)


class SpeechDetectorTest(unittest.TestCase):
    def test_the_bundled_model_works_as_a_stream(self):
        detector, noise = T.SpeechDetector(), np.random.default_rng(0)
        for _ in range(10):
            probs = detector(noise.normal(0, 0.01, T.BLOCK).astype(np.float32))
            self.assertEqual(probs.shape, (T.BLOCK // T.WINDOW,))
            self.assertLess(probs.max(), T.SPEECH_ON)
        np.testing.assert_array_equal(detector(np.zeros(T.BLOCK, dtype=np.float32)), 0)


@unittest.skipUnless(sys.platform == "win32", "Windows power classes")
class FastCoresTest(unittest.TestCase):
    def power_class(self):
        state = (ctypes.c_ulong * 3)(1)
        ctypes.windll.kernel32.GetProcessInformation(ctypes.c_void_p(-1), 4, state, ctypes.sizeof(state))
        return state[1], state[2]  # (1, 0) = never throttle, (0, 0) = Windows decides

    def test_fast_only_while_transcribing(self):
        with contextlib.suppress(RuntimeError), T.fast_cores():
            self.assertEqual(self.power_class(), (1, 0))
            raise RuntimeError("a phrase failed")
        self.assertEqual(self.power_class(), (0, 0))


class DropEchoTest(unittest.TestCase):
    PC = words("the build is green on all platforms but the installer needs a signature", start=10)

    def kept(self, mic, **kwargs):
        keep, echo = T.drop_echo(mic, self.PC, **kwargs)
        return "".join(w for _, w in keep).strip(), echo

    def test_the_speakers_heard_by_the_mic(self):
        self.assertEqual(self.kept([(t + 0.05, w) for t, w in self.PC]), ("", True))

    def test_misheard_words_go_too(self):
        mic = [(t + 0.05, " bill" if w == " build" else w) for t, w in self.PC]
        self.assertEqual(self.kept(mic), ("", True))

    def test_my_answer_after_the_echo_stays(self):
        mic = [(t + 0.05, w) for t, w in self.PC] + words("Yes, tomorrow.", start=16.5)
        self.assertEqual(self.kept(mic), ("Yes, tomorrow.", True))

    def test_talking_over_the_pc_stays(self):
        mine = "sorry can we first talk about the budget please"
        self.assertEqual(self.kept(words(mine, start=11)), (mine, False))

    def test_repeating_it_later_stays(self):
        mine = "the build is green on all platforms"
        self.assertEqual(self.kept(words(mine, start=30)), (mine, False))

    def test_one_shared_word_is_a_coincidence_unless_there_was_echo_before(self):
        mic = [(10.4, " build")]
        self.assertEqual(self.kept(mic), ("build", False))
        self.assertEqual(self.kept(mic, echo_known=True), ("", True))


class TranscribeWorkerTest(unittest.TestCase):
    def setUp(self):
        self.session = T.Session({"Mic": "", "PC": ""}, queue.Queue())
        self.engine = mock.Mock(device="cpu", time_error=0.0)
        self.engine.transcribe.side_effect = lambda clip, language: self.texts[int(clip[0])]
        patch = mock.patch.object(T, "log_error")
        patch.start()
        self.addCleanup(patch.stop)

    def say(self, source, start, end, number):
        self.session.inbox.put(T.Phrase(start, next(self.session.order), source, end, np.full(16000, number)))

    def transcript(self):
        return [(source, text) for source, (_, _, text) in events(self.session, "text")]

    def test_text_comes_in_the_order_people_started_talking(self):
        self.texts = [words("a long question"), words("yes")]
        self.session.progress["PC"] = (10.0, time.perf_counter())  # still talking since second 10
        worker = run_worker(self.session, self.engine)
        self.say("Mic", 12.0, 12.5, 1)
        time.sleep(0.4)
        self.assertEqual(self.transcript(), [])  # held back: the PC spoke first
        self.say("PC", 10.0, 15.0, 0)
        self.session.progress.clear()
        self.session.capturing.clear()
        worker.join(5)
        self.assertEqual(self.transcript(), [("PC", "a long question"), ("Mic", "yes")])

    def test_a_silent_source_does_not_hold_back_the_other(self):
        self.texts = [words("hello")]
        self.session.progress["PC"] = (10.0, time.perf_counter() - 60)  # its thread hangs
        worker = run_worker(self.session, self.engine)
        self.say("Mic", 12.0, 12.5, 0)
        time.sleep(0.5)
        self.assertEqual(self.transcript(), [("Mic", "hello")])
        self.session.capturing.clear()
        worker.join(5)

    def test_one_bad_phrase_is_skipped(self):
        self.texts = {1: words("still here")}
        self.say("PC", 1.0, 2.0, 0)  # KeyError
        self.say("PC", 3.0, 4.0, 1)
        self.session.capturing.clear()
        run_worker(self.session, self.engine).join(5)
        self.assertEqual(self.transcript(), [("PC", "still here")])
        self.assertEqual(events(self.session, "error"), [])

    def test_a_broken_model_ends_the_session_with_an_error(self):
        self.texts = {}
        for i in range(4):
            self.say("PC", i, i + 0.5, 0)
        run_worker(self.session, self.engine).join(5)
        self.assertEqual(len(events(self.session, "error")), 1)
        self.assertTrue(self.session.stop.is_set())
        self.assertEqual(events(self.session, "stopped"), [("Model", None)])


    def test_a_model_that_cannot_be_loaded_ends_the_session_with_an_error(self):
        with mock.patch.object(T, "ParakeetEngine", side_effect=OSError("no internet")):
            run_worker(self.session, None, models_key="another model").join(5)
        self.assertEqual(events(self.session, "error"), [("Model", "no internet")])
        self.assertTrue(self.session.stop.is_set())
        self.assertEqual(events(self.session, "stopped"), [("Model", None)])


class CaptureTest(unittest.TestCase):
    def setUp(self):
        self.session = T.Session({"PC": ""}, queue.Queue())
        for name, value in (("SpeechDetector", LoudIsSpeech), ("pick_device", lambda s, c: self.device)):
            patch = mock.patch.object(T, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.device = Device("speakers")

    def test_a_disconnected_device_only_interrupts(self):
        opened = []

        def record(device, stop):
            opened.append(device.id)
            yield from blocks(talk(1))
            if len(opened) == 1:
                raise RuntimeError("Error 0x88890004")
            stop.set()

        with mock.patch.object(T, "record_blocks", record), mock.patch.object(self.session.stop, "wait"):
            T.capture_worker("PC", self.session)
        self.assertEqual(len(opened), 2)
        self.assertEqual(events(self.session, "problem"), [("PC", "disconnected - retrying...")])
        self.assertEqual(self.session.inbox.qsize(), 2)  # what was said before and after
        self.assertEqual(self.session.capturing, set())

    def test_a_device_that_cannot_be_opened_is_never_shown_as_working(self):
        def record(device, stop):
            if events(self.session, "problem"):
                stop.set()
            raise RuntimeError("Error 0x8889000a")
            yield

        with mock.patch.object(T, "record_blocks", record), mock.patch.object(self.session.stop, "wait"):
            T.capture_worker("PC", self.session)
        self.assertEqual(events(self.session, "device"), [])
        self.assertEqual(events(self.session, "problem"),
                         [("PC", "another app has exclusive use of it - retrying...")] * 2)

    def test_it_follows_a_new_default_device(self):
        opened = []

        def record(device, stop):
            opened.append(device.id)
            while not stop.is_set():
                self.device = Device("headphones")  # plugged in while recording
                if device.id == "headphones":
                    stop.set()
                clock[0] += 2
                yield clock[0], pause(0.16)

        clock = [100.0]
        with mock.patch.object(T, "record_blocks", record), \
                mock.patch.object(T.time, "perf_counter", lambda: clock[0]):
            T.capture_worker("PC", self.session)
        self.assertEqual(opened, ["speakers", "headphones"])


    def test_a_muted_mic_is_pointed_out(self):
        def record(device, stop):
            for part in (pause(8), talk(1)):
                for when, block in blocks(part):
                    clock[0] += T.BLOCK / T.RATE
                    yield clock[0], block
            stop.set()

        clock, session = [100.0], T.Session({"Mic": ""}, queue.Queue())
        with mock.patch.object(T, "record_blocks", record), \
                mock.patch.object(T.time, "perf_counter", lambda: clock[0]):
            T.capture_worker("Mic", session)
        notes = [(kind, text) for kind, _, text in list(session.events.queue) if kind in ("device", "problem")]
        self.assertEqual(notes, [("device", "speakers"), ("problem", "no sound at all - is it muted?"),
                                 ("device", "speakers")])


class PickDeviceTest(unittest.TestCase):
    """A headset often has one name for both its speaker and its microphone."""

    def setUp(self):
        speakers = [Device("out-1", "Speakers"), Device("out-2", "Headset")]
        mics = [Device("in-1", "Mic Array"), Device("in-2", "Headset")]
        for name, value in {
            "all_speakers": lambda: speakers, "default_speaker": lambda: speakers[1],
            "default_microphone": lambda: mics[0],
            "all_microphones": lambda include_loopback=False: (
                [Device(s.id + self.suffix, s.name) for s in speakers] if include_loopback else []) + mics,
        }.items():
            patch = mock.patch.object(T.sc, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_it_records_the_speaker_not_the_mic_of_the_same_name(self):
        for self.suffix in ("", ".monitor"):  # WASAPI, PulseAudio
            self.assertEqual(T.pick_device("PC", "").id, "out-2" + self.suffix)
            self.assertEqual(T.pick_device("PC", "out-1").id, "out-1" + self.suffix)

    def test_an_unplugged_choice_falls_back_to_the_default(self):
        self.suffix = ""
        self.assertEqual(T.pick_device("Mic", "in-2").id, "in-2")
        self.assertEqual(T.pick_device("Mic", "gone").id, "in-1")


@unittest.skipUnless(sys.platform == "win32", "WASAPI")
class RecordBlocksTest(unittest.TestCase):
    def record(self, script):
        """Play a script of (clock, [(packet time, seconds of sound)]), one entry per look at the device."""
        clock, stop, steps = [100.0], threading.Event(), iter(script)

        def packets(recorder):
            try:
                clock[0], found = next(steps)
            except StopIteration:
                stop.set()
                return []
            return [(when, np.ones(round(seconds * T.RATE), dtype=np.float32)) for when, seconds in found]

        device = mock.MagicMock(isloopback=True)
        with mock.patch.object(T, "wasapi_packets", packets), \
                mock.patch.object(T.time, "perf_counter", lambda: clock[0]), mock.patch.object(stop, "wait"):
            return list(T.record_blocks(device, stop))

    def test_audio_buffered_during_a_stall_is_neither_lost_nor_preceded_by_silence(self):
        # The model took 2 s to load: the next look at the device finds all of it.
        result = self.record([(100.1, [(100.0, 0.1)]), (102.1, [(100.1 + i / 100, 0.01) for i in range(200)])])
        audio = np.concatenate([block for _, block in result])
        self.assertEqual(audio.sum(), round(2.1 * T.RATE))
        self.assertTrue(audio[:round(2.1 * T.RATE)].all())

    def test_silence_is_filled_in_so_that_times_stay_right(self):
        result = self.record([(100.1, [(100.0, 0.1)]), (100.6, []), (101.2, [(101.0, 0.2)])])
        audio = np.concatenate([block for _, block in result])
        self.assertTrue(audio[:1600].all())
        self.assertFalse(audio[1600:15900].any())
        self.assertAlmostEqual(np.flatnonzero(audio)[1600] / T.RATE, 1.0, delta=0.01)
        for (a, _), (b, _) in zip(result, result[1:]):
            self.assertAlmostEqual(b - a, T.BLOCK / T.RATE, delta=0.02)

    def test_devices_that_do_not_report_the_time(self):
        result = self.record([(100.1, [(0.0, 0.1)]), (100.2, [(0.0, 0.1)]), (100.3, [(0.0, 0.1)])])
        self.assertEqual(sum(block.sum() for _, block in result), round(0.3 * T.RATE))
        self.assertLess(len(result), 4)


class RecordBlocksWithPulseAudioTest(unittest.TestCase):
    def test_times_count_samples_but_follow_the_clock(self):
        clock, stop = [100.0], threading.Event()
        # Real time, then a 2 s stall after which the buffered blocks arrive at once, then real time again.
        delays = iter([0.16] * 5 + [2.0] + [0.0] * 11 + [0.16] * 5)

        def record(numframes):
            clock[0] += next(delays, 0)
            if delays.__length_hint__() == 0:
                stop.set()
            return np.ones((numframes, 1), dtype=np.float32)

        device = mock.MagicMock()
        device.recorder.return_value.__enter__.return_value.record = record
        with mock.patch.object(T.sys, "platform", "linux"), \
                mock.patch.object(T.time, "perf_counter", lambda: clock[0]):
            times = [when for when, _ in T.record_blocks(device, stop)]
        self.assertEqual(len(times), 22)
        self.assertEqual(times, sorted(times))
        self.assertAlmostEqual(times[0], 100.0, delta=0.01)
        self.assertAlmostEqual(times[-1], clock[0] - 0.16, delta=0.51)


class AppTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name in ("DATA_DIR", "SAVE_DIR"):
            patch = mock.patch.object(T, name, os.path.join(folder.name, name))
            patch.start()
            self.addCleanup(patch.stop)
        self.app = self.open_app()

    def open_app(self):
        try:
            root = tk.Tk()
        except tk.TclError as e:
            self.skipTest(f"no display: {e}")
        root.withdraw()
        app = T.App(root)
        app.wall_clock = 0.0
        self.addCleanup(self.kill, app)
        return app

    @staticmethod
    def kill(app):
        """End the app the hard way, like a crash."""
        if app.recovery_lock:
            app.recovery_lock.close()
        with contextlib.suppress(tk.TclError):
            app.root.destroy()

    def lines(self):
        return self.app.transcript().split("\n")

    def test_paragraphs(self):
        add = self.app.append
        self.app.timestamps.set(False)
        add("PC", 0, 5, "One.")
        add("PC", 6, 9, "Two.")         # a short pause: same paragraph
        add("PC", 30, 33, "Three.")     # a long one
        add("Mic", 33, 35, "Four.")     # someone else
        self.assertEqual(self.lines(), ["[PC] One. Two.", "[PC] Three.", "[Mic] Four."])

    def test_a_long_monologue_is_split_at_sentence_ends(self):
        for i in range(1000):
            self.app.append("Mic", i, i + 1, "This is a sentence of nine words, more or less.")
        self.assertLess(max(map(len, self.lines())), 1.2 * T.PARAGRAPH_CHARS)
        self.assertTrue(all(line.endswith(".") for line in self.lines()))

    def test_timestamps_show_when_the_paragraph_was_spoken(self):
        self.app.append("PC", 0, 5, "One.")
        self.assertRegex(self.lines()[0], r"^\d\d:\d\d:\d\d \[PC\] One\.$")

    def test_notes_typed_after_the_transcript_stay_on_their_own_line(self):
        self.app.timestamps.set(False)
        self.app.append("PC", 0, 5, "One.")
        self.app.text.insert("end-1c", "\nmy note")
        self.app.append("PC", 5, 6, "Two.")
        self.assertEqual(self.lines(), ["[PC] One. Two.", "my note"])

    def test_the_instruction_says_who_is_who(self):
        self.app.append("Mic", 0, 5, "Welcome to the lecture.")
        self.assertIn("other people in the room", self.app.report_markdown())
        self.app.append("PC", 5, 6, "Hi.")
        self.assertIn("[Mic] are me", self.app.report_markdown())

    def test_a_crash_loses_nothing(self):
        self.app.append("PC", 0, 5, "Important.")
        self.app.session_var.set("weekly")
        self.app.autosave()
        self.kill(self.app)
        self.app = self.open_app()
        self.assertIn("Important.", self.app.transcript())
        self.assertEqual(self.app.session_var.get(), "weekly")
        self.assertTrue(self.app.is_unsaved())

    def test_a_second_window_leaves_the_first_ones_text_alone(self):
        self.app.append("PC", 0, 5, "First window.")
        self.app.autosave()
        second = self.open_app()
        self.assertEqual(second.transcript(), "")
        self.assertNotEqual(second.recovery_path, self.app.recovery_path)

    def test_save(self):
        self.app.append("PC", 0, 5, "Important.")
        self.app.session_var.set("a/b: c?")
        self.assertTrue(self.app.save())
        self.assertEqual(os.listdir(T.SAVE_DIR), ["a_b_ c_.md"])
        self.assertFalse(self.app.is_unsaved())
        self.app.autosave()
        self.assertFalse(os.path.exists(self.app.recovery_path))

    def test_a_failed_save_is_reported_and_keeps_the_text(self):
        self.app.append("PC", 0, 5, "Important.")
        with mock.patch.object(T, "write_file", side_effect=OSError("disk full")), \
                mock.patch.object(T.messagebox, "showerror") as shown:
            self.assertFalse(self.app.save())
        shown.assert_called_once()
        self.assertTrue(self.app.is_unsaved())

    def test_closing_asks_about_unsaved_text(self):
        self.app.append("PC", 0, 5, "Important.")
        with mock.patch.object(T.messagebox, "askyesnocancel", return_value=None) as ask:
            self.app.on_close()
        ask.assert_called_once()
        self.assertIn("Important.", self.app.transcript())  # Cancel: still open
        with mock.patch.object(T.messagebox, "askyesnocancel", return_value=True):
            self.app.on_close()
        self.assertEqual(len(os.listdir(T.SAVE_DIR)), 1)
        with self.assertRaises(tk.TclError):
            self.app.root.state()

    def test_closing_while_recording_first_finishes_the_text(self):
        app = self.app
        app.session = session = T.Session(app.wanted, app.events)
        app.append("PC", 0, 5, "Important.")
        app.on_close()
        self.assertTrue(session.stop.is_set())

        def ask(*args):  # closed again without waiting; the session ends while the question is open
            app.handle("text", "PC", (5, 6, "The end."))
            app.handle("stopped", "Model", None)
            app.root.update()
            return True

        with mock.patch.object(T.messagebox, "askyesnocancel", side_effect=ask) as asked:
            app.on_close()
        asked.assert_called_once()
        path = os.path.join(T.SAVE_DIR, os.listdir(T.SAVE_DIR)[0])
        with open(path, encoding="utf-8") as f:
            self.assertIn("Important. The end.", f.read())

    def test_problems_are_shown_until_they_are_over(self):
        app = self.app
        app.session = T.Session(app.wanted, app.events)
        app.handle("problem", "Mic", "disconnected - retrying...")
        app.handle("level", "PC", (0.1, True))
        self.assertEqual(app.activity["text"], "[Mic] disconnected - retrying...   [PC] hearing speech...")
        app.handle("device", "Mic", "USB mic")
        self.assertEqual(app.activity["text"], "[PC] hearing speech...")
        self.assertEqual(app.notes["Mic"]["text"], "USB mic")

    def test_choices_are_remembered(self):
        self.app.source_on["PC"].set(False)
        self.app.chosen["Mic"] = ("usb-1", "USB mic")
        self.app.language_box.set("Multilingual")
        self.app.on_language()
        self.app.model_box.set("Whisper small")
        self.app.use_gpu.set(True)
        self.app.on_close()
        self.app.recovery_lock.close()
        app = self.open_app()
        self.assertEqual(app.wanted, {"Mic": "usb-1", "PC": None})
        self.assertEqual(app.boxes["Mic"].get(), "USB mic (not connected)")
        self.assertEqual(app.selected_model()[2], "small")
        self.assertFalse(app.use_gpu.get())  # on purpose: a forgotten tick must not drain the battery

    def test_damaged_settings_are_ignored(self):
        for text in ("", "[]", '{"devices": {"Mic": 5}}', json.dumps({"devices": {"Mic": ["x"]}})):
            with open(self.app.settings_path(), "w", encoding="utf-8") as f:
                f.write(text)
            self.app.load_settings()
            self.assertEqual(self.app.wanted, {"Mic": "", "PC": ""})


if __name__ == "__main__":
    unittest.main()
