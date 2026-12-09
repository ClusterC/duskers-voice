"""Duskers voice commands: speak anytime, the command is typed into the game console.

Run:      python duskers_voice.py            (always listening; Esc quits)
Test mic: python duskers_voice.py --test
Check parsing without audio: python duskers_voice.py --selftest
"""

import argparse
import ctypes
import json
import os
import queue
import re
import sys
import threading
import time

import numpy as np
import sounddevice as sd
import winsound
from pynput import keyboard
from pynput.keyboard import Controller as KBController, Key

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000

try:  # Thai output in a cp1252 console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ---------------------------------------------------------------- config
CONFIG = {
    "sherpa_model": "sherpa-onnx-zipformer-thai-2024-06-20",  # Thai model folder inside model_dir
    "num_threads": 4,               # CPU threads for the recognizer (this machine has 10 cores)
    "model_dir": os.path.join(HERE, "models"),   # keep downloaded models next to this script (E:), not on C:
    "language": "th",               # the Thai model is Thai only; kept for the log line
    "device": None,                 # mic index (see --list-devices), None = auto pick
    "send_enter": True,
    "only_when_duskers_focused": True,
    "game_window": "Duskers",       # exact window title; the status window also says "Duskers ..."
    "key_delay": 0.05,              # seconds between keys: the game drops keys typed in one burst
    "enter_delay": 0.12,            # pause before Enter so the last key is accepted first
    "phrases_file": os.path.join(HERE, "phrases.json"),
    "log_file": os.path.join(HERE, "voice_log.txt"),   # every heard segment is appended here (UTF-8)
    "status_window": True,          # small always-on-top window with the heard text (cmd cannot show Thai)
    "ai_fallback": False,           # True = send unmatched speech to the AI model (adds up to 15 s per phrase)
}

UI_QUEUE = queue.Queue()            # log lines waiting for the status window

# Commands that will lose drones or end the run; they need the word "confirm"/"ยืนยัน".
DANGER = ("exit", "destruct", "commandeer")

# Commands the game actually accepts; anything outside this is dropped (constrained decoding).
# From game_commands.json. Cheat/dev-only commands are left out on purpose (wtf, die, dbf,
# brute, swarm, bot, slime, damage, breakall, breakshield, speedboost, radiate, killdoor,
# breakrooms, restart_same, run, a, d) so a stray word cannot trigger them.
VOCAB = frozenset((
    "navigate", "gather", "tow", "scan", "sensor", "motion", "turret", "shield",
    "stealth", "sonic", "pry", "teleport", "probe", "generator",
    "exit", "status", "info", "open", "close", "dock", "flag", "time", "swap",
    "commandeer", "pickup", "loot", "destruct", "alias", "transport", "reroute",
    "power", "cannon", "decontaminate", "overload", "solder", "begin", "end", "help",
    "clear", "degauss", "static", "toggle", "openall", "closeall", "powerall", "scanall",
    "areasensorall", "pa", "sa", "nr", "tree", "reloadalias", "list", "listall",
    "discard", "drop", "repair", "interface", "lure", "mine", "stun", "trap",
    "shipscan", "survey", "defense", "show", "hide", "remote",
))


# ---------------------------------------------------------------- text -> command
TH_DIGIT = {
    "ศูนย์": 0, "หนึ่ง": 1, "นึง": 1, "สอง": 2, "ยี่": 2, "สาม": 3, "สี่": 4, "ห้า": 5,
    "หก": 6, "เจ็ด": 7, "แปด": 8, "เก้า": 9, "เอ็ด": 1,
}
# the model sometimes writes Thai digits (เปิดประตู๓); the game needs "open d3"
TH_DIGITS = {c: str(i) for i, c in enumerate("๐๑๒๓๔๕๖๗๘๙")}
TH_TENS = {"สิบ": 10, "ยี่สิบ": 20, "สามสิบ": 30, "สี่สิบ": 40, "ห้าสิบ": 50,
           "หกสิบ": 60, "เจ็ดสิบ": 70, "แปดสิบ": 80, "เก้าสิบ": 90}
EN_ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
           "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
           "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
           "nineteen": 19, "twenty": 20}
EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
           "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}

# spoken word -> game token (applied longest key first)
REPLACE = {
    # room / door / airlock
    "ประตูอากาศ": "a", "แอร์ล็อก": "a", "แอร์ล็อค": "a", "ห้อง": "r", "ประตู": "d", "โดรน": "",
    "room": "r", "rooms": "r", "door": "d", "doors": "d", "airlock": "a", "airlocks": "a",
    "drone": "", "drones": "",
    # verbs
    "นำทาง": "navigate", "ไปที่": "navigate", "ออกไป": "navigate", "ไป": "navigate", "เคลื่อนที่": "navigate",
    "navigate": "navigate", "nav": "navigate", "move": "navigate", "go": "navigate",
    "เก็บของ": "gather", "เก็บ": "gather", "gather": "gather",
    "จ่ายไฟ": "generator", "เปิดไฟ": "generator", "generator": "generator", "power": "generator",
    "ลาก": "tow", "tow": "tow",
    "สแกน": "scan", "scan": "scan",
    "เซนเซอร์": "sensor", "sensor": "sensor",
    "โมชั่น": "motion", "motion": "motion",
    "ป้อมปืน": "turret", "ป้อม": "turret", "turret": "turret",
    "โล่": "shield", "เกราะ": "shield", "shield": "shield",
    "อำพราง": "stealth", "พราง": "stealth", "stealth": "stealth",
    "โซนิก": "sonic", "sonic": "sonic",
    "งัด": "pry", "pry": "pry",
    "เทเลพอร์ต": "teleport", "วาร์ป": "teleport", "teleport": "teleport",
    "พร็อบ": "probe", "probe": "probe",
    "ออก": "exit", "exit": "exit",
    "สถานะ": "status", "สเตตัส": "status", "status": "status",
    "ข้อมูล": "info", "info": "info",
    "เปิด": "open", "open": "open",
    "ปิด": "close", "close": "close",
    "ช่วย": "help", "help": "help",
    "ทำเครื่องหมาย": "flag", "flag": "flag",
    "เทียบท่า": "dock", "เทียบ": "dock", "dock": "dock",
    "เวลา": "time", "time": "time",
    "เคลียร์": "clear", "clear": "clear",
    "สลับ": "swap", "หยิบ": "pickup", "pickup": "pickup",
    # connectors / fillers
    "แล้วก็": ";", "แล้ว": ";", "และ": ";", "then": ";",
    "ที่": "", "ให้": "", "หน่อย": "", "ครับ": "", "ค่ะ": "", "นะ": "", "ขอ": "", "เอา": "",
    "ด้วย": "", "หน้าจอ": "", "จอ": "", "ก็": "", "จะ": "", "ตัวเอง": "",
    "ทั้งหมด": "all", "ทุกตัว": "all", "ทุกอย่าง": "all", "หมด": "all",
    "the": "", "to": "", "please": "", "a": "",
}
FILLER = ("", ";")

_ORD = sorted(REPLACE, key=len, reverse=True)


def _num_words(text):
    for _w, tens, pat in _EN_TENS_PAT:
        text = re.sub(pat, lambda m, t=tens: str(t + EN_ONES.get(m.group(1), 0)), text)
    for word, val in sorted(EN_ONES.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(r"\b%s\b" % word, str(val), text)
    for tens, val in sorted(TH_TENS.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(tens + r"(เอ็ด|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า)?",
                      lambda m, t=val: str(t + (TH_DIGIT.get(m.group(1), 0) if m.group(1) else 0)), text)
    for word, val in sorted(TH_DIGIT.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(word, str(val))
    return text


_EN_TENS_PAT = [(w, v, r"\b%s[\s-]?(one|two|three|four|five|six|seven|eight|nine)\b" % w)
                for w, v in EN_TENS.items()]


def _reorder_navigate(segment):
    tokens = segment.split()
    if "navigate" not in tokens:
        return segment
    tokens.remove("navigate")
    numbers = [t for t in tokens if t.isdigit()]
    targets = [t for t in tokens if re.fullmatch(r"[rda]\d+", t)]
    rest = [t for t in tokens if t not in numbers and t not in targets]
    return " ".join(["navigate"] + numbers + targets + rest)


def normalize(text):
    t = text.lower().strip()
    t = "".join(TH_DIGITS.get(ch, ch) for ch in t)
    t = _num_words(t)
    for word in _ORD:
        rep = REPLACE[word]
        if word.isascii() and word.isalpha():
            t = re.sub(r"\b%s\b" % re.escape(word), rep, t)
        else:
            # Thai has no word spaces: pad so tokens do not glue together
            t = t.replace(word, " %s " % rep)
    t = re.sub(r"\b([rda])\s+(\d[\d\s]*)", lambda m: m.group(1) + re.sub(r"\s+", "", m.group(2)), t)  # "room 12" / "room 1 2" -> r12
    t = re.sub(r"[^\w\s;]", " ", t)
    parts = [" ".join(s.split()) for s in t.split(";")]
    parts = [" ".join(p for p in s.split() if p not in FILLER) for s in parts]
    parts = [p for p in (_reorder_navigate(s) for s in parts) if p.strip()]
    return "; ".join(parts).strip()


ROOM_RE = re.compile(r"^[rda]\d+$")
NUM_RE = re.compile(r"^\d+$")


def is_valid_command(cmd):
    for part in cmd.split(";"):
        tokens = part.split()
        if not tokens:
            continue
        head = tokens[0]
        if head in VOCAB:
            if any(t != "all" and not (ROOM_RE.match(t) or NUM_RE.match(t)) for t in tokens[1:]):
                return False
            continue
        if len(tokens) == 1 and (ROOM_RE.match(head) or NUM_RE.match(head)):
            continue  # bare room code / number, e.g. "r12" / "12"
        return False
    return True


def load_phrases(path):
    try:
        with open(path, encoding="utf-8") as f:
            return {k.lower().strip(): v for k, v in json.load(f).items()}
    except (OSError, ValueError):
        return {}


def to_command(text, phrases):
    raw = " ".join(text.lower().split())
    cmd = phrases[raw] if raw in phrases else normalize(text)
    return cmd if is_valid_command(cmd) else ""


# ---------------------------------------------------------------- audio + output
def pick_device():
    if CONFIG["device"] is not None:
        return CONFIG["device"]
    skip = ("voicemeeter", "sound mapper", "steam streaming", "wave", "point",
            "primary sound capture")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and not any(s in d["name"].lower() for s in skip):
            return i
    return None


def load_model():
    """Load the offline sherpa-onnx Thai recognizer, preferring the int8 (fast) files."""
    import sherpa_onnx

    folder = os.path.join(CONFIG["model_dir"], CONFIG["sherpa_model"])
    if not os.path.isdir(folder):
        raise SystemExit("Thai model folder not found: %s\nDownload it into %s (see README)."
                         % (folder, CONFIG["model_dir"]))

    def pick(prefix):
        names = sorted(n for n in os.listdir(folder)
                       if n.startswith(prefix) and n.endswith(".onnx"))
        if not names:
            raise SystemExit("no %s*.onnx in %s" % (prefix, folder))
        names.sort(key=lambda n: "int8" not in n)  # int8 first
        return os.path.join(folder, names[0])

    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=pick("encoder"),
        decoder=pick("decoder"),
        joiner=pick("joiner"),
        tokens=os.path.join(folder, "tokens.txt"),
        num_threads=CONFIG["num_threads"],
        sample_rate=SR,
        feature_dim=80,
        decoding_method="greedy_search",
    )


def transcribe(model, audio, language):
    """Return (text, language). The Thai model has no language detection, so "th" is fixed."""
    audio = np.asarray(audio, dtype=np.float32).flatten()
    if len(audio) < SR * 0.25:
        return "", "-"
    # 0.3s of leading silence: without it the model drops the first syllable ("ปิด" -> "ประตู")
    audio = np.concatenate([np.zeros(int(SR * 0.3), dtype=np.float32), audio])
    try:
        stream = model.create_stream()
        stream.accept_waveform(SR, audio)
        model.decode_stream(stream)
        return stream.result.text.strip(), "th"
    except Exception as e:  # a bad clip must not kill the loop
        print("transcribe failed: %s" % e)
        return "", "-"


def duskers_focused():
    u = ctypes.windll.user32
    buf = ctypes.create_unicode_buffer(512)
    u.GetWindowTextW(u.GetForegroundWindow(), buf, 512)
    # exact title: the status window ("Duskers voice - ...") also contains the word
    return buf.value.strip().casefold() == CONFIG["game_window"].casefold()


def send_command(text, kb=None):
    """Type into the focused game window. One key at a time: Unity drops a fast burst."""
    kb = kb or KBController()
    for ch in text:
        kb.type(ch)
        time.sleep(CONFIG["key_delay"])
    if CONFIG["send_enter"]:
        time.sleep(CONFIG["enter_delay"])
        kb.press(Key.enter)
        kb.release(Key.enter)


# ---------------------------------------------------------------- feedback + decision
def decide(cmd, text, focused):
    """Pure decision for one segment -> (action, reason). No audio, no side effects.

    action: "send" | "drop" | "confirm" | "skip"; reason is the log label.
    """
    if not text:
        return "drop", "no speech"
    if not cmd:
        return "drop", "not a command"
    if any(cmd.startswith(d) or re.search(r"(^|; )%s\b" % d, cmd) for d in DANGER):
        if not re.search(r"confirm|ยืนยัน", text.lower()):
            return "confirm", "needs confirm"
    if not focused:
        return "skip", "skipped: Duskers not the active window"
    return "send", "sent"


def log_line(msg):
    """Print one timestamped line, append it to the log file, and show it in the status window."""
    line = "%s  %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line)
    try:
        with open(CONFIG["log_file"], "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        print("log write failed: %s" % e)
    UI_QUEUE.put(line)


def ui_loop():
    """Status window: cmd cannot show Thai, so the heard text is shown here instead."""
    import tkinter as tk

    root = tk.Tk()
    root.title("Duskers voice - ได้ยินอะไร")
    root.attributes("-topmost", True)
    root.geometry("620x300+30+30")
    root.configure(bg="#101014")
    head = tk.Label(root, text="บรรทัดล่าสุดอยู่ล่างสุด", font=("Leelawadee UI", 11),
                    fg="#8ab4f8", bg="#101014", anchor="w")
    head.pack(fill="x", padx=10, pady=(8, 0))
    text = tk.Text(root, font=("Leelawadee UI", 12), bg="#181820", fg="#eaeaea",
                   wrap="word", relief="flat", padx=8, pady=6)
    text.pack(fill="both", expand=True, padx=10, pady=8)
    text.configure(state="disabled")

    def pump():
        while True:
            try:
                line = UI_QUEUE.get_nowait()
            except queue.Empty:
                break
            text.configure(state="normal")
            text.insert("end", line + "\n")
            text.see("end")
            text.configure(state="disabled")
        root.after(250, pump)

    pump()
    root.mainloop()


def log_segment(dur, lang, text, elapsed, result):
    log_line("dur=%.1fs lang=%s heard=%r took=%.1fs -> %s" % (dur, lang, text, elapsed, result))


def log_header(device):
    name = "?"
    try:
        # query_devices(None) returns every device, so fall back to the default input index
        name = sd.query_devices(device if device is not None else sd.default.device[0])["name"]
    except Exception:
        pass
    log_line("start  model=%s  language=%s  mic=%s: %s" % (CONFIG["sherpa_model"], CONFIG["language"], device, name))


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="record 3s and print the command (no game)")
    ap.add_argument("--selftest", action="store_true", help="check parsing, no audio")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                print(i, d["name"])
        return

    if args.selftest:
        run_selftest()
        return

    phrases = load_phrases(CONFIG["phrases_file"])
    import listen
    import nl_command

    if args.test:
        print("Recording 3 seconds, speak now...")
        winsound.Beep(800, 120)
        audio = sd.rec(int(SR * 3), samplerate=SR, channels=1, dtype="float32",
                       device=pick_device())
        sd.wait()
        winsound.Beep(500, 120)
        text, _lang = transcribe(load_model(), audio, CONFIG["language"])
        print("heard  :", text)
        print("command:", to_command(text, phrases))
        print("natural:", nl_command.text_to_command(text, phrases))
        return

    print("Loading Thai speech model '%s' from %s ..." % (CONFIG["sherpa_model"], CONFIG["model_dir"]))
    model = load_model()

    def handle(audio):
        dur = len(audio) / float(SR)
        t0 = time.time()
        text, lang = transcribe(model, audio, CONFIG["language"])
        # AI fallback can take up to 15 s, so it is off by default; rules-only answers in ~0.15 s
        if CONFIG["ai_fallback"]:
            cmd = nl_command.text_to_command(text, phrases) if text else ""
        else:
            cmd = to_command(text, phrases) if text else ""
        elapsed = time.time() - t0
        focused = (not CONFIG["only_when_duskers_focused"]) or duskers_focused()
        action, reason = decide(cmd, text, focused)
        if action == "send":
            cmd = re.sub(r"confirm|ยืนยัน", "", cmd).strip()
            send_command(cmd)
            reason = "sent: %s" % cmd
        elif action == "confirm":
            winsound.Beep(300, 400)
        elif action == "skip":
            winsound.Beep(300, 200)
        log_segment(dur, lang, text, elapsed, reason)

    work = queue.Queue(maxsize=3)  # keeps the mic read while a command is processed

    def worker():
        while True:
            audio = work.get()
            if audio is None:
                return
            handle(audio)

    threading.Thread(target=worker, daemon=True).start()
    quit_listener = keyboard.Listener(
        # os._exit: the listen loop blocks inside a PortAudio read, so a flag set by Esc
        # would only be seen after the next speech segment
        on_press=lambda k: os._exit(0) if k == Key.esc else None)
    quit_listener.start()
    device = pick_device()
    if CONFIG["status_window"]:
        threading.Thread(target=ui_loop, daemon=True).start()
    log_header(device)
    print("Ready. Speak anytime. Esc quits.")
    try:
        for audio in listen.stream(device=device):
            winsound.Beep(900, 60)  # short cue: speech captured, transcribing
            try:
                work.put_nowait(audio)
            except queue.Full:
                log_line("-> dropped: busy")
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------- self check
def run_selftest():
    cases = {
        "navigate one to room twelve": "navigate 1 r12",
        "navigate drone one to room twelve": "navigate 1 r12",
        "ไปห้องสิบสอง": "navigate r12",
        "เก็บของทั้งหมด": "gather all",
        "gather all": "gather all",
        "navigate one to room twenty three": "navigate 1 r23",
        "open door eight": "open d8",
        "ไปห้อง 12": "navigate r12",
        # new: room code read digit-by-digit / number words
        "room one two": "r12",
        "ห้องหนึ่งสอง": "r12",
        "room twelve": "r12",
        "สิบสอง": "12",
        "navigate one to room one two": "navigate 1 r12",
        # new: spoken variants heard in the user's real speech
        "เปิดประตู นึง": "open d1",
        "เปิดประตูยี่": "open d2",
        "สเตตัส": "status",
        "ขอสถานะหน่อย": "status",
        "เอาโดรนหนึ่งไปห้องสิบสอง": "navigate 1 r12",
        "เปิดประตู๓": "open d3",
    }
    bad = 0
    for text, want in cases.items():
        got = normalize(text)
        ok = got == want
        bad += not ok
        print("%s  %-38s -> %-20s (want %s)" % ("OK " if ok else "FAIL", text, got, want))
    if normalize("close all then navigate one to room one") != "close all; navigate 1 r1":
        print("FAIL chained commands: %s" % normalize("close all then navigate one to room one"))
        bad += 1
    if to_command("ไปห้องสิบสอง", {"ไปห้องสิบสอง": "navigate 1 r12"}) != "navigate 1 r12":
        print("FAIL phrase map override")
        bad += 1
    if to_command("hello world", {}) != "":
        print("FAIL vocab guard: %s" % to_command("hello world", {}))
        bad += 1
    # gameplay commands must pass the guard, the dev/cheat ones must not
    for t in ("drop", "repair all", "powerall", "lure", "mine", "trap", "stun",
              "toggle d1", "shipscan", "degauss", "scanall", "discard", "survey", "commandeer"):
        if to_command(t, {}) != t:
            print("FAIL vocab accepts: %-12s -> %r" % (t, to_command(t, {})))
            bad += 1
    for t in ("wtf", "die", "dbf", "damage", "slime"):
        if to_command(t, {}) != "":
            print("FAIL vocab rejects: %-12s -> %r" % (t, to_command(t, {})))
            bad += 1

    # decide(): the per-segment decision, exercised without any audio
    decision_cases = [
        ("gather all", "gather all", True, ("send", "sent")),
        ("", "hello world", True, ("drop", "not a command")),
        ("exit", "exit", True, ("confirm", "needs confirm")),
        ("gather all", "gather all", False,
         ("skip", "skipped: Duskers not the active window")),
        ("exit", "exit confirm", True, ("send", "sent")),  # confirm then send
        ("", "", True, ("drop", "no speech")),
    ]
    for cmd, text, focused, want in decision_cases:
        got = decide(cmd, text, focused)
        ok = got == want
        bad += not ok
        print("%s  decide(%r, %r, %s) -> %r (want %r)"
              % ("OK " if ok else "FAIL", cmd, text, focused, got, want))

    # send_command(): every key goes out on its own with a pause, then Enter (the game
    # drops characters typed as one burst). Fake keyboard, no real input.
    class FakeKB:
        def __init__(self):
            self.events = []

        def type(self, ch):
            self.events.append(ch)

        def press(self, key):
            self.events.append(key)

        def release(self, key):
            self.events.append("/" + str(key))

    real_delay = CONFIG["key_delay"]
    try:
        CONFIG["key_delay"] = 0.01
        fake = FakeKB()
        send_command("d12", kb=fake)
        ok = (fake.events[:3] == ["d", "1", "2"]
              and fake.events[3] == Key.enter
              and fake.events[4] == "/" + str(Key.enter))
        bad += not ok
        print("%s  send_command keys one by one -> %r" % ("OK " if ok else "FAIL", fake.events))
    finally:
        CONFIG["key_delay"] = real_delay

    # log without audio: write one line to a temp log, read it back, leave no file behind
    import tempfile
    real_log = CONFIG["log_file"]
    tmp_log = os.path.join(tempfile.gettempdir(), "voice_log_selftest.txt")
    try:
        CONFIG["log_file"] = tmp_log
        if os.path.exists(tmp_log):
            os.remove(tmp_log)
        log_segment(1.8, "en", "open door eight", 0.4, "sent: open d8")
        with open(tmp_log, encoding="utf-8") as f:
            line = f.read().strip().splitlines()[-1]
        ok = "heard='open door eight'" in line and line.endswith("-> sent: open d8")
        bad += not ok
        print("%s  log write -> %s" % ("OK " if ok else "FAIL", line))
    finally:
        CONFIG["log_file"] = real_log
        if os.path.exists(tmp_log):
            os.remove(tmp_log)

    print("selftest: %s" % ("FAILED" if bad else "passed"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
