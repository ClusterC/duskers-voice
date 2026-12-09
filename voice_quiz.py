"""Say each phrase in quiz_phrases.json; score what the recognizer heard.

Run:     double-click quiz.bat  (or python voice_quiz.py)   -> Thai window, no typing into the game
         python voice_quiz.py --console                      -> same quiz in the terminal
Check:   python voice_quiz.py --selftest                     -> phrase list vs expected commands, no audio

Each recording is saved to quiz_recordings/ so a bad result can be replayed later.
"""

import json
import os
import sys
import threading
import time
import wave

import numpy as np
import sounddevice as sd
import winsound

import duskers_voice as dv
import listen

HERE = os.path.dirname(os.path.abspath(__file__))
QUIZ = os.path.join(HERE, "quiz_phrases.json")
OUT_DIR = os.path.join(HERE, "quiz_recordings")
RESULTS = os.path.join(HERE, "quiz_results.txt")
RECORD_TIMEOUT = 12.0  # seconds to wait for one spoken phrase


def record_one(device):
    """Wait for one speech segment from the mic; None on timeout."""
    seg = listen.SpeechSegmenter()
    deadline = time.time() + RECORD_TIMEOUT
    with sd.InputStream(samplerate=listen.SR, channels=1, dtype="float32", device=device) as mic:
        while time.time() < deadline:
            data, _ = mic.read(listen.BLOCK)
            for s in seg.feed(np.asarray(data, dtype=np.float32).reshape(-1)):
                return s
    return None


def save_wav(path, audio):
    a = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(listen.SR)
        w.writeframes((a * 32767).astype(np.int16).tobytes())


def selftest():
    rows = json.load(open(QUIZ, encoding="utf-8"))
    phrases = dv.load_phrases(dv.CONFIG["phrases_file"])
    bad = 0
    for row in rows:
        got = dv.to_command(row["say"], phrases)
        ok = got == row["want"]
        bad += not ok
        print("%s %-26s -> %-14r (want %r)" % ("OK  " if ok else "FAIL", row["say"], got, row["want"]))
    print("selftest: %s" % ("passed" if not bad else "FAILED"))
    return 1 if bad else 0


def run_quiz(rows, model, device, phrases, on_prompt, on_result):
    """One phrase at a time; callbacks carry every user-visible line."""
    results = []
    for i, row in enumerate(rows, 1):
        on_prompt(i, len(rows), row["say"], row["want"])
        winsound.Beep(900, 150)
        audio = record_one(device)
        if audio is None:
            on_result(i, "", "", False, 0.0, "ไม่ได้ยินเสียง")
            results.append((row, "", "", False, 0.0))
            continue
        save_wav(os.path.join(OUT_DIR, "%02d.wav" % i), audio)
        t0 = time.time()
        text, _lang = dv.transcribe(model, audio, "th")
        elapsed = time.time() - t0
        got = dv.to_command(text, phrases)
        ok = got == row["want"]
        on_result(i, text, got, ok, elapsed, "")
        results.append((row, text, got, ok, elapsed))
        time.sleep(1.2)  # let the user read the result before the next beep

    passed = sum(1 for r in results if r[3])
    with open(RESULTS, "a", encoding="utf-8") as f:
        f.write("%s  passed %d/%d\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), passed, len(results)))
        for row, text, got, ok, elapsed in results:
            f.write("%s  say=%r want=%r got=%r heard=%r took=%.2fs\n"
                    % ("PASS" if ok else "FAIL", row["say"], row["want"], got, text, elapsed))
    return results, passed


def run_gui(rows, model, device, phrases):
    import tkinter as tk

    ui = ("Leelawadee UI", 20)
    root = tk.Tk()
    root.title("ทดสอบคำสั่งเสียง Duskers")
    root.geometry("820x460")
    root.configure(bg="#101014")

    prompt = tk.Label(root, text="กดปุ่ม เริ่ม แล้วพูดตามประโยคที่ขึ้นบนจอ\n(มีเสียง beep ก่อนทุกประโยค)",
                      font=ui, fg="#f2f2f2", bg="#101014", wraplength=760, justify="center")
    prompt.pack(expand=True, fill="both", padx=24, pady=12)
    status = tk.Label(root, text="", font=("Leelawadee UI", 14), fg="#7fc4ff", bg="#101014",
                      wraplength=760, justify="center")
    status.pack(fill="x", padx=24)
    log = tk.Text(root, height=7, font=("Leelawadee UI", 12), bg="#181820", fg="#dddddd",
                  relief="flat", padx=10, pady=8)
    log.pack(fill="both", expand=True, padx=24, pady=12)
    log.configure(state="disabled")

    def set_text(widget, value):
        widget.configure(text=value)

    def add_log(value):
        log.configure(state="normal")
        log.insert("end", value + "\n")
        log.see("end")
        log.configure(state="disabled")

    def on_prompt(i, total, say, want):
        root.after(0, lambda: set_text(prompt, "[%d/%d] พูด: %s" % (i, total, say)))
        root.after(0, lambda: set_text(status, "ควรได้คำสั่ง: %s" % want))

    def on_result(i, text, got, ok, elapsed, note):
        msg = note or ("ได้ยิน: %s\n-> %s  (%s, %.2f วิ)"
                       % (text, got or "-", "ถูก" if ok else "ผิด", elapsed))
        root.after(0, lambda: set_text(status, msg))
        root.after(0, lambda: add_log("%02d %s  %s" % (i, "PASS" if ok else "FAIL", msg.replace("\n", " | "))))

    def worker(btn):
        btn.configure(state="disabled", text="กำลังทดสอบ...")
        add_log("--- เริ่มทดสอบ ---")
        results, passed = run_quiz(rows, model, device, phrases, on_prompt, on_result)
        root.after(0, lambda: set_text(prompt, "จบแล้ว: ผ่าน %d/%d" % (passed, len(results))))
        root.after(0, lambda: set_text(status, "ผลละเอียดต่อท้าย quiz_results.txt"))
        root.after(0, lambda: btn.configure(state="normal", text="ทดสอบใหม่"))

    btn = tk.Button(root, text="เริ่ม", font=("Leelawadee UI", 15), bg="#2a6df4", fg="white",
                    activebackground="#4a8dff", relief="flat", padx=28, pady=8,
                    command=lambda: threading.Thread(target=worker, args=(btn,), daemon=True).start())
    btn.pack(pady=(0, 16))

    add_log("ไมค์: %s" % sd.query_devices(device)["name"])
    add_log("ไฟล์เสียงจะถูกเก็บไว้ในโฟลเดอร์ quiz_recordings")
    root.mainloop()


def run_console(rows, model, device, phrases):
    def on_prompt(i, total, say, want):
        print("\n[%d/%d] พูด: %s   (ควรได้ %s)" % (i, total, say, want))

    def on_result(i, text, got, ok, elapsed, note):
        print("   %s" % (note or "ได้ยิน: %r\n   -> %r  %s  (%.2f วิ)"
                         % (text, got, "PASS" if ok else "FAIL", elapsed)))

    results, passed = run_quiz(rows, model, device, phrases, on_prompt, on_result)
    print("\nผ่าน %d/%d" % (passed, len(results)))
    return 0


def main():
    if "--selftest" in sys.argv:
        return selftest()

    rows = json.load(open(QUIZ, encoding="utf-8"))
    phrases = dv.load_phrases(dv.CONFIG["phrases_file"])
    os.makedirs(OUT_DIR, exist_ok=True)
    device = dv.pick_device()
    model = dv.load_model()
    if "--console" in sys.argv:
        return run_console(rows, model, device, phrases)
    run_gui(rows, model, device, phrases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
