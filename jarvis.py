"""Jarvis: offline Hinglish voice assistant. Say "Hey Jarvis" or press Ctrl+Alt+J."""
import json
import logging
import os
import queue
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta

import numpy as np

from understand import best_match, is_yes, rank_files, similarity, understand, which_choice

HERE = os.path.dirname(os.path.abspath(__file__))
RATE, BLOCK = 16000, 1280  # 80 ms blocks
DEFAULTS = {"wake_word": True, "wake_sensitivity": 0.5, "chat_model": "ternary-bonsai-2-2b-mlx-2bit",
            "chat_device": "auto", "speech_model": "small", "extra_folders": []}
NEVER_OPEN = {".exe", ".bat", ".cmd", ".ps1", ".msi", ".vbs", ".js", ".scr", ".com", ".reg", ".lnk", ".jar", ".hta", ".wsf"}
SKIP = {"node_modules", "__pycache__", "venv", "appdata", "$recycle.bin"}


def load(name, default):
    try:
        with open(os.path.join(HERE, name), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def save(name, data):
    tmp = os.path.join(HERE, name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(HERE, name))


class Ears:
    """Microphone, wake word and speech-to-text. Audio stays in memory and is never saved."""

    def __init__(self, cfg):
        from faster_whisper import WhisperModel
        from openwakeword.model import Model
        self.cfg = cfg
        self.wake = Model(wakeword_models=["hey_jarvis_v0.1"], inference_framework="onnx")
        self.stt = WhisperModel(os.path.join(HERE, "models", "whisper-" + cfg["speech_model"]), device="cpu", compute_type="int8")
        self.q = queue.Queue()
        self.recent = deque(maxlen=25)
        self.stream = None

    def open(self):
        if self.stream is None:
            import sounddevice as sd
            s = sd.RawInputStream(samplerate=RATE, blocksize=BLOCK, channels=1, dtype="int16",
                                  callback=lambda data, *_: self.q.put(np.frombuffer(bytes(data), np.int16)))
            s.start()
            self.stream = s

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.flush()

    def flush(self):
        while not self.q.empty():
            self.q.get_nowait()

    def heard_wake_word(self):
        try:
            frame = self.q.get(timeout=0.2)
        except queue.Empty:
            return False
        self.recent.append(level(frame))
        if max(self.wake.predict(frame).values()) >= self.cfg["wake_sensitivity"]:
            self.wake.reset()
            return True
        return False

    def record(self, beep, beep_after=0.0, wait=6.0, longest=15.0):
        """Records one sentence; stops after about a second of quiet."""
        frames, levels = deque(maxlen=6), deque(self.recent, maxlen=40)
        kept, talking, quiet, t, beeped = [], 0, 0, 0.0, False
        step = BLOCK / RATE
        while t < longest:
            if not beeped and not kept and t >= beep_after:
                beep()
                self.flush()
                beeped = True
            try:
                f = self.q.get(timeout=2)
            except queue.Empty:
                raise RuntimeError("microphone gave no sound")
            t += step
            lv = level(f)
            levels.append(lv)
            loud = lv > min(1500, max(200, 3 * float(np.percentile(levels, 10))))
            if not kept:
                frames.append(f)
                talking = talking + 1 if loud else 0
                if talking >= 3 and t > 0.4:
                    kept = list(frames)
                elif t > wait:
                    return None
            else:
                kept.append(f)
                quiet = 0 if loud else quiet + 1
                if quiet * step >= 1.0:
                    break
        return np.concatenate(kept).astype(np.float32) / 32768 if kept else None

    def transcribe(self, audio):
        _, _, probs = self.stt.detect_language(audio)
        p = dict(probs)
        # Hindi is often mistaken for Urdu, so count both as Hindi.
        lang = "en" if p.get("en", 0) > p.get("hi", 0) + p.get("ur", 0) else "hi"
        segs, _ = self.stt.transcribe(audio, language=lang, beam_size=3, vad_filter=True,
                                      condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs if s.no_speech_prob < 0.8).strip()


def level(frame):
    return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))


class Brain:
    """Runs the Bonsai-2:2b AI model on this laptop with PyTorch."""

    def __init__(self, cfg, hindi_voice):
        import bonsai
        self.bonsai = bonsai
        self.model, self.tokenizer = bonsai.load(cfg.get("chat_model"), device=cfg.get("chat_device", "auto"))
        self.max_context, self.max_new_tokens = 4096, 300
        self._stop, self._streamer = threading.Event(), None
        script = ("Reply in the language the user used. Write Hindi in Devanagari script."
                  if hindi_voice else "Reply in simple Hinglish written in Roman letters, or in English if the user spoke English.")
        self.system = ("You are Jarvis, a friendly voice assistant on a laptop in India. Your answer is read aloud: use one to "
                       "three short sentences, no lists, no markdown, no emojis. " + script + " You have no internet, so say so "
                       "if asked about news, prices or anything recent. If you are not sure of a fact, a law or a case, say you "
                       "are not sure; never invent citations. You cannot perform actions, so never claim that you did one. "
                       "The user's words come from speech recognition and may contain small mistakes.")
        self.history = deque(maxlen=8)

    def stop(self):
        self._stop.set()
        streamer = self._streamer
        if streamer is not None:
            try:
                streamer.stop()
            except Exception:
                pass

    def sentences(self, text):
        import torch
        from transformers import TextIteratorStreamer
        from transformers.generation.logits_process import LogitsProcessorList
        from transformers.generation.stopping_criteria import StoppingCriteriaList
        msgs = [{"role": "system", "content": self.system + datetime.now().strftime(" It is %A, %d %B %Y, %I:%M %p.")}]
        msgs += list(self.history) + [{"role": "user", "content": text}]
        prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        limit = max(256, self.max_context - self.max_new_tokens)
        if ids.shape[1] > limit:
            ids = torch.cat([ids[:, :256], ids[:, -(limit - 256):]], dim=1)
        ids = ids.to(self.model.device)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        stop, errors = threading.Event(), []
        self._stop, self._streamer = stop, streamer
        kwargs = {
            "input_ids": ids, "attention_mask": torch.ones_like(ids), "streamer": streamer,
            "max_new_tokens": self.max_new_tokens, "do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "pad_token_id": 248044, "eos_token_id": [248046, 248044],
            "logits_processor": LogitsProcessorList([self.bonsai.presence_penalty(1.5, 64)]),
            "stopping_criteria": StoppingCriteriaList([self.bonsai.stop_when(stop)]),
        }

        def generate():
            try:
                with torch.inference_mode():
                    self.model.generate(**kwargs)
            except Exception as exc:
                errors.append(exc)
                streamer.end()

        thread = threading.Thread(target=generate, daemon=True)
        thread.start()
        full, buf = "", ""
        try:
            for piece in streamer:
                if stop.is_set():
                    break
                if not piece:
                    continue
                piece = re.sub(r"</?think>", "", piece)
                full += piece
                buf += re.sub(r"[*#`_]", "", piece)
                while (m := re.search(r"[.!?।]\s", buf)):
                    yield buf[:m.end()].strip()
                    buf = buf[m.end():]
            if errors:
                raise errors[0]
            if buf.strip():
                yield buf.strip()
        finally:
            stop.set()
            if self._streamer is streamer:
                self._streamer = None
            thread.join(timeout=5)
        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": full.strip()}]


class Jarvis:
    def __init__(self, cfg, pc, ears, voice, brain, tray=None):
        self.cfg, self.pc, self.ears, self.voice, self.brain, self.tray = cfg, pc, ears, voice, brain, tray
        self.pressed, self.quit = threading.Event(), threading.Event()
        self.wake_on = cfg["wake_word"]
        self.reminders = load("reminders.json", [])
        self.apps, self.folders = {}, pc.known_folders()
        self.files, self.files_at = [], 0

    # ---------- speaking and listening ----------
    def t(self, roman, hindi):
        return hindi if self.voice.hindi else roman

    def say(self, roman, hindi=None):
        self.voice.start(self.t(roman, hindi or roman))
        self.wait_speech()

    def wait_speech(self):
        """Waits until speech ends. Pressing the hotkey cuts it short; the press then starts a new command."""
        while self.voice.busy():
            if self.pressed.is_set() or self.quit.is_set():
                self.voice.stop()
                break
            time.sleep(0.05)
        self.ears.flush()

    def state(self, name):
        if self.tray:
            self.tray.state(name)

    def beep(self):
        import winsound
        winsound.Beep(880, 120)

    def listen(self, beep_after=0.0, wait=6.0):
        self.pressed.clear()
        self.state("listening")
        self.ears.open()
        audio = self.ears.record(self.beep, beep_after, wait)
        self.state("thinking")
        return self.ears.transcribe(audio) if audio is not None else ""

    def ask(self, roman, hindi):
        self.say(roman, hindi)
        return self.listen()

    # ---------- main loop ----------
    def run(self):
        threading.Thread(target=self.refresh, daemon=True).start()
        self.say("Jarvis ready hai.", "जार्विस तैयार है।")
        while not self.quit.is_set():
            try:
                self.check_reminders()
                self.state("idle" if self.wake_on else "paused")
                if self.wake_on:
                    self.ears.open()
                    woke = self.ears.heard_wake_word()
                else:
                    self.ears.close()
                    woke = self.pressed.wait(0.3) and False
                if self.pressed.is_set():
                    self.pressed.clear()
                    self.ears.flush()
                    self.converse(0.0)
                elif woke:
                    self.converse(0.8)
            except Exception:
                logging.exception("problem in main loop")
                self.ears.close()
                time.sleep(1)
                try:
                    self.say("Sorry, kuch gadbad ho gayi.", "माफ़ कीजिए, कुछ गड़बड़ हो गई।")
                except Exception:
                    pass
                time.sleep(4)

    def converse(self, beep_after):
        text = self.listen(beep_after)
        if not text and beep_after:
            text = self.listen()
        if text:
            self.handle(text)
        self.ears.flush()

    def handle(self, text):
        intent, d = understand(text)
        getattr(self, "do_" + intent)(**d)

    def refresh(self):
        try:
            self.apps = self.pc.start_apps()
        except Exception:
            logging.exception("could not list apps")
        self.index_files()

    # ---------- files ----------
    def index_files(self):
        found, roots = [], list(self.folders.values()) + self.cfg["extra_folders"]
        for root in dict.fromkeys(roots):
            for base, dirs, names in os.walk(root):
                dirs[:] = [x for x in dirs if x.lower() not in SKIP and not x.startswith(".")]
                found += [(os.path.join(base, x), 0, True) for x in dirs]
                for n in names:
                    p = os.path.join(base, n)
                    if os.path.splitext(n)[1].lower() in NEVER_OPEN or n.startswith("~$") or n.lower() == "desktop.ini":
                        continue
                    try:
                        found.append((p, os.stat(p).st_mtime, False))
                    except OSError:
                        pass
                if len(found) > 300000:
                    break
        self.files, self.files_at = found, time.time()

    def find(self, query, kind):
        if time.time() - self.files_at > 300:
            self.index_files()
        pool = [(p, m) for p, m, is_dir in self.files
                if is_dir == (kind == "folder") and (kind != "pdf" or p.lower().endswith(".pdf"))]
        return rank_files(query, pool)

    def do_file(self, query, kind):
        if not query:
            query = self.ask("Kaun si file?", "कौन सी फ़ाइल?")
            if not query:
                return
        if kind == "folder":
            name = best_match(query, self.folders)
            if name:
                self.pc.open_path(self.folders[name])
                return self.say(f"{name} khol diya.", f"{name} खोल दिया।")
        hits = self.find(query, kind)
        if not hits:
            return self.say(f"{query} naam se kuch nahi mila.", f"{query} नाम से कुछ नहीं मिला।")
        top = [h for h in hits if h[0] >= hits[0][0] - 0.1][:3]
        choice = 0
        if len(top) > 1:
            names = ". ".join(f"{i + 1}: {self.nice(h[2])}" for i, h in enumerate(top))
            answer = self.ask(f"Ye mile. {names}. Kaun sa kholun?", f"ये मिले। {names}. कौन सा खोलूँ?")
            choice = which_choice(answer, len(top))
            if choice is None:
                return self.say("Theek hai, kuch nahi khola.", "ठीक है, कुछ नहीं खोला।")
        self.pc.open_path(top[choice][2])
        self.say(f"{self.nice(top[choice][2])} khol raha hoon.", f"{self.nice(top[choice][2])} खोल रहा हूँ।")

    @staticmethod
    def nice(path):
        return re.sub(r"[_\-]+", " ", os.path.splitext(re.split(r"[\\/]", path)[-1])[0])

    # ---------- apps and windows ----------
    def do_open(self, name):
        app = best_match(name, self.apps)
        site = best_match(name, self.pc.SITES, 0.85)
        if app and not (site and similarity(name, site) > similarity(name, app)):
            self.pc.launch_app(self.apps[app])
            return self.say(f"{app} khol raha hoon.", f"{app} खोल रहा हूँ।")
        if site:
            self.pc.open_url(self.pc.SITES[site])
            return self.say(f"{site} khol raha hoon.", f"{site} खोल रहा हूँ।")
        folder = best_match(name, self.folders)
        self.do_file(folder or name, "folder" if folder else "")

    def do_close(self, name):
        wins = self.pc.open_windows()
        best = max((max(similarity(name, prog), similarity(name, re.split(r" [-–—] ", title)[-1])) for _, title, prog in wins), default=0)
        if best < 0.78:
            return self.say(f"{name} khula hua nahi dikha.", f"{name} खुला हुआ नहीं दिखा।")
        for h, title, prog in wins:
            if max(similarity(name, prog), similarity(name, re.split(r" [-–—] ", title)[-1])) == best:
                self.pc.close_window(h)
        self.say(f"{name} band kar raha hoon.", f"{name} बंद कर रहा हूँ।")

    def do_youtube(self, query):
        self.pc.youtube(query)
        self.say("YouTube par dhoondh raha hoon.", "यूट्यूब पर ढूँढ रहा हूँ।")

    def do_web(self, query):
        self.pc.web_search(query)
        self.say("Google par search kar raha hoon.", "गूगल पर सर्च कर रहा हूँ।")

    # ---------- laptop controls ----------
    def do_volume_step(self, by):
        self.pc.volume_step(by)

    def do_volume_set(self, level):
        self.pc.volume_set(level)

    def do_mute(self):
        self.pc.mute()

    def do_screenshot(self):
        self.pc.screenshot(self.folders.get("Pictures", HERE))
        self.say("Screenshot Pictures folder mein save kar diya.", "स्क्रीनशॉट Pictures फ़ोल्डर में सेव कर दिया।")

    def do_lock(self):
        self.pc.lock()

    def do_sleep(self):
        self.say("Laptop ko sula raha hoon.", "लैपटॉप को सुला रहा हूँ।")
        self.pc.sleep()

    def do_shutdown(self, restart=False):
        a = self.ask(f"Laptop {'restart' if restart else 'band'} kar doon? Haan ya nahi?",
                     f"लैपटॉप {'रीस्टार्ट' if restart else 'बंद'} कर दूँ? हाँ या नहीं?")
        if not is_yes(a):
            return self.say("Theek hai, nahi kar raha.", "ठीक है, नहीं कर रहा।")
        self.pc.shutdown(restart)
        self.say("Bees second mein ho jayega.", "बीस सेकंड में हो जाएगा।")

    def do_restart(self):
        self.do_shutdown(True)

    # ---------- time, battery, briefing ----------
    def do_time(self):
        now = datetime.now().strftime("%I:%M %p").lstrip("0")
        self.say(f"Abhi {now} ho rahe hain.", f"अभी {now} हो रहे हैं।")

    def do_date(self):
        d = datetime.now().strftime("%A, %d %B %Y")
        self.say(f"Aaj {d} hai.", f"आज {d} है।")

    def battery_line(self):
        b = self.pc.battery()
        if not b:
            return ""
        return self.t(f"Battery {b[0]} percent hai{', charging par' if b[1] else ''}.",
                      f"बैटरी {b[0]} प्रतिशत है{', चार्जिंग पर' if b[1] else ''}।")

    def do_battery(self):
        self.say(self.battery_line() or self.t("Battery ki jaankari nahi mili.", "बैटरी की जानकारी नहीं मिली।"))

    def do_briefing(self):
        now = datetime.now()
        hi = ("Good morning", "सुप्रभात") if now.hour < 12 else ("Hello", "नमस्ते")
        today = [r for r in self.reminders if datetime.fromisoformat(r["at"]).date() == now.date()]
        parts = [self.t(*hi) + ".", self.t(f"Aaj {now:%A, %d %B} hai.", f"आज {now:%A, %d %B} है।"), self.battery_line()]
        parts.append(self.spoken_list(today) if today else self.t("Aaj ka koi reminder nahi hai.", "आज का कोई रिमाइंडर नहीं है।"))
        self.say(" ".join(parts))

    # ---------- reminders ----------
    @staticmethod
    def when_words(at):
        now, clock = datetime.now(), at.strftime("%I:%M %p").lstrip("0")
        gap = (at.date() - now.date()).days
        return clock if gap == 0 else f"tomorrow {clock}" if gap == 1 else f"{at:%d %B} {clock}"

    def spoken_list(self, items):
        items = sorted(items, key=lambda r: r["at"])
        n = len(items)
        text = ". ".join(f"{self.when_words(datetime.fromisoformat(r['at']))}: {r['what']}" for r in items[:6]) + "."
        return self.t(f"{n} reminder hain. {text}", f"{n} रिमाइंडर हैं। {text}")

    def do_reminder_add(self, when, what):
        from understand import clean, parse_when
        if not what:
            what = self.ask("Kya yaad dilana hai?", "क्या याद दिलाना है?")
            if not what:
                return
        if when is None:
            when, _ = parse_when(clean(self.ask("Kitne baje?", "कितने बजे?")), datetime.now())
        if when is None:
            return self.say("Time samajh nahi aaya, reminder nahi lagaya.", "समय समझ नहीं आया, रिमाइंडर नहीं लगाया।")
        self.reminders.append({"at": when.isoformat(timespec="seconds"), "what": what})
        save("reminders.json", self.reminders)
        w = self.when_words(when)
        self.say(f"Theek hai, {w} par yaad dilaunga: {what}.", f"ठीक है, {w} पर याद दिलाऊँगा: {what}.")

    def do_reminders_list(self):
        if not self.reminders:
            return self.say("Koi reminder nahi hai.", "कोई रिमाइंडर नहीं है।")
        self.say(self.spoken_list(self.reminders))

    def do_reminders_clear(self):
        n = len(self.reminders)
        if n and is_yes(self.ask(f"Saare {n} reminder hata doon?", f"सारे {n} रिमाइंडर हटा दूँ?")):
            self.reminders = []
            save("reminders.json", self.reminders)
            self.say("Hata diye.", "हटा दिए।")
        else:
            self.say("Kuch nahi hataya.", "कुछ नहीं हटाया।")

    def check_reminders(self):
        now = datetime.now()
        due = [r for r in self.reminders if datetime.fromisoformat(r["at"]) <= now]
        if not due:
            return
        self.reminders = [r for r in self.reminders if r not in due]
        save("reminders.json", self.reminders)
        for r in due:
            at = datetime.fromisoformat(r["at"])
            late = now - at > timedelta(minutes=5)
            if self.tray:
                self.tray.notify(r["what"], f"Reminder, {at:%d %b %I:%M %p}")
            self.say((f"Ye reminder {self.when_words(at)} ka tha: " if late else "Yaad dila raha hoon: ") + r["what"],
                     (f"यह रिमाइंडर {self.when_words(at)} का था: " if late else "याद दिला रहा हूँ: ") + r["what"])

    # ---------- conversation ----------
    def do_nothing(self):
        pass

    def do_chat(self, text):
        try:
            for sentence in self.brain.sentences(text):
                self.state("speaking")
                self.voice.start(sentence)
                if self.pressed.is_set() or self.quit.is_set():
                    self.brain.stop()
                    break
        except Exception:
            logging.exception("chat model failed")
            self.brain.stop()
            return self.say("Mera AI brain abhi chal nahi raha. Jarvis folder mein jarvis-errors.log dekhiye.",
                            "मेरा AI दिमाग़ अभी चल नहीं रहा। Jarvis फ़ोल्डर में jarvis-errors.log देखिए।")
        self.wait_speech()


class Tray:
    COLOURS = {"idle": "#2f80ed", "paused": "#8a8f98", "listening": "#27ae60", "thinking": "#f2994a", "speaking": "#9b51e0"}
    LABELS = {"idle": "Say Hey Jarvis, or press Ctrl+Alt+J", "paused": "Mic off. Press Ctrl+Alt+J to talk",
              "listening": "Listening", "thinking": "Thinking", "speaking": "Speaking"}

    def __init__(self):
        import pystray
        from PIL import Image, ImageDraw
        self.now, self.jarvis, self.images = None, None, {}
        for name, colour in self.COLOURS.items():
            im = Image.new("RGBA", (64, 64))
            d = ImageDraw.Draw(im)
            d.ellipse((4, 4, 60, 60), outline=colour, width=8)
            d.ellipse((22, 22, 42, 42), fill=colour)
            self.images[name] = im
        self.icon = pystray.Icon("Jarvis", self.images["thinking"], "Jarvis is starting", pystray.Menu(
            pystray.MenuItem("Talk now (Ctrl+Alt+J)", lambda: self.jarvis and self.jarvis.pressed.set(), default=True),
            pystray.MenuItem("Listen for Hey Jarvis", self.toggle, checked=lambda _: bool(self.jarvis and self.jarvis.wake_on)),
            pystray.MenuItem("Quit", self.stop)))
        self.icon.run_detached()

    def toggle(self):
        if self.jarvis:
            self.jarvis.wake_on = not self.jarvis.wake_on
            self.jarvis.cfg["wake_word"] = self.jarvis.wake_on
            save("config.json", self.jarvis.cfg)

    def stop(self):
        if self.jarvis:
            self.jarvis.quit.set()
        else:
            self.icon.stop()
            os._exit(0)

    def state(self, name):
        if name != self.now:
            self.now = name
            self.icon.icon, self.icon.title = self.images[name], "Jarvis: " + self.LABELS[name]

    def notify(self, text, title):
        try:
            self.icon.notify(text, title)
        except Exception:
            logging.exception("notification failed")


def main():
    # Only errors are logged. What you say is never written to disk, except reminders you set.
    logging.basicConfig(filename=os.path.join(HERE, "jarvis-errors.log"), level=logging.ERROR, format="%(asctime)s %(message)s")
    import socket
    only = socket.socket()
    try:
        only.bind(("127.0.0.1", 47615))
    except OSError:
        return  # already running
    os.environ["HF_HUB_OFFLINE"] = "1"
    import laptop
    tray = Tray()
    try:
        cfg = {**DEFAULTS, **load("config.json", {})}
        voice = laptop.Voice()
        j = Jarvis(cfg, laptop, Ears(cfg), voice, Brain(cfg, bool(voice.hindi)), tray)
        tray.jarvis = j

        def hotkey():
            if laptop.hotkey_loop(j.pressed.set) is False:
                tray.notify("Ctrl+Alt+J is used by another app. Click the Jarvis icon to talk instead.", "Jarvis")
        threading.Thread(target=hotkey, daemon=True).start()
        j.run()
        j.ears.close()
    except Exception:
        logging.exception("Jarvis could not start")
        tray.notify("Could not start. See jarvis-errors.log in the Jarvis folder.", "Jarvis")
        time.sleep(8)
    tray.icon.stop()


if __name__ == "__main__":
    sys.exit(main())
