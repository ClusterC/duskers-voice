"""Translate free speech-to-text output into a valid Duskers game command."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time

import shutil

import duskers_voice as dv

# Windows: "opencode" resolves to an extensionless sh script; use the .cmd shim instead
_OPENCODE = (shutil.which("opencode.cmd") or shutil.which("opencode.exe")
             or shutil.which("opencode") or "opencode")
OPCODE = [_OPENCODE, "run", "--format", "json", "-m", "dotblue/deepseek/deepseek-v4.1-flash"]
RUNNER_TIMEOUT = 15
CACHE_FILE = "nl_cache.json"
MAX_CACHE = 500
_CACHE = {}
_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), CACHE_FILE)


def _prompt(text):
    vocab = " ".join(sorted(dv.VOCAB))
    return (
        "You are the voice command parser for the game Duskers. "
        "Convert the spoken text into the exact game command. "
        "If unsure, answer NONE. "
        "Allowed commands: %s. Examples: navigate 1 r12, gather all, open d8. "
        "Reply with only the command, no explanation, no markdown. "
        "Spoken text: %s" % (vocab, text)
    )


def _opencode_runner(prompt, timeout=RUNNER_TIMEOUT):
    try:
        proc = subprocess.run(OPCODE + [prompt], capture_output=True, timeout=timeout,
                              check=False, encoding="utf-8", errors="replace")
    except Exception:
        return ""
    text = ""
    # opencode --format json prints one JSON event per line (NDJSON)
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict) and ev.get("type") == "text":
            part = ev.get("part")
            t = part.get("text") if isinstance(part, dict) else None
            if not t:
                t = ev.get("text")
            if t:
                text = str(t)
    return text.strip()


def _call_runner(runner, prompt):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        return ex.submit(runner, prompt).result(timeout=RUNNER_TIMEOUT) or ""
    except Exception:
        return ""
    finally:
        ex.shutdown(wait=False)


_TH_WORDS = tuple(k for k in dv.REPLACE if not k.isascii())


def _might_be_command(text):
    """Cheap gate so idle chatter is not sent to the model (5s + one session each)."""
    t = text.lower()
    return any(w in dv.VOCAB for w in t.split()) or any(k in t for k in _TH_WORDS)


def _load_cache():
    global _CACHE
    if not _CACHE:
        try:
            with open(_CACHE_PATH, encoding="utf-8") as f:
                data = json.load(f)
            _CACHE = dict(data) if isinstance(data, dict) else {}
        except Exception:
            _CACHE = {}
    return _CACHE


def _save_cache():
    global _CACHE
    if len(_CACHE) > MAX_CACHE:
        _CACHE = dict(list(_CACHE.items())[-MAX_CACHE:])
    tmp = _CACHE_PATH + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_CACHE, f)
        os.replace(tmp, _CACHE_PATH)
    except Exception:
        pass


def text_to_command(text, phrases, runner=_opencode_runner):
    key = " ".join(text.lower().split())
    cache = _load_cache()
    if key in cache:
        return cache[key]
    cmd = dv.to_command(text, phrases) or ""
    if not cmd and runner is not False and _might_be_command(text):
        cmd = _call_runner(runner, _prompt(text)) or ""
    cmd = cmd if dv.is_valid_command(cmd) else ""
    if cmd:  # never cache a miss, or one timeout would stick to that phrase forever
        cache[key] = cmd
        _save_cache()
    return cmd


def run_selftest():
    bad = 0

    def report(name, ok, extra=""):
        nonlocal bad
        bad += not ok
        print("%s  %s %s" % ("OK " if ok else "FAIL", name, extra))

    calls = {"n": 0}

    def fake_ok(prompt):
        calls["n"] += 1
        return "navigate 1 r12"

    def fake_invalid(prompt):
        calls["n"] += 1
        return "navigate hello"

    def fake_none(prompt):
        calls["n"] += 1
        return "ไม่แน่ใจ"

    def fake_slow(prompt):
        calls["n"] += 1
        time.sleep(20)
        return "navigate 1 r12"

    global _CACHE, _CACHE_PATH
    _CACHE = {}
    _CACHE_PATH = os.path.join(tempfile.gettempdir(), "nl_cache_selftest_%d.json" % time.time())

    got = text_to_command("gather all", {}, runner=fake_ok)
    report("known fast path", got == "gather all" and calls["n"] == 0, "got=%r calls=%d" % (got, calls["n"]))

    got = text_to_command("hello there friend", {}, runner=fake_ok)
    report("chatter skips runner", got == "" and calls["n"] == 0, "got=%r calls=%d" % (got, calls["n"]))

    got = text_to_command("scan quickly everything", {}, runner=fake_ok)
    report("unknown via runner", got == "navigate 1 r12" and calls["n"] == 1, "got=%r calls=%d" % (got, calls["n"]))

    got = text_to_command("navigate baz qux", {}, runner=fake_invalid)
    report("runner invalid -> empty", got == "", "got=%r" % got)

    got = text_to_command("gather corge grault", {}, runner=fake_none)
    report("runner NONE -> empty", got == "", "got=%r" % got)

    t0 = time.time()
    got = text_to_command("survey slowly now", {}, runner=fake_slow)
    elapsed = time.time() - t0
    report("runner slow -> empty, no hang", got == "" and elapsed < 20, "got=%r elapsed=%.1f" % (got, elapsed))

    calls["n"] = 0
    got1 = text_to_command("repair fast now", {}, runner=fake_ok)
    got2 = text_to_command("repair fast now", {}, runner=fake_ok)
    report("cache hit skips runner", calls["n"] == 1 and got1 == got2 == "navigate 1 r12", "calls=%d got=%r/%r" % (calls["n"], got1, got2))

    got = text_to_command("gather all", {}, runner=False)
    report("runner False fast", got == "gather all", "got=%r" % got)

    print("selftest: %s" % ("FAILED" if bad else "passed"))
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("text", nargs="?", default=None)
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return
    if args.text:
        cmd = text_to_command(args.text, {})
        print(cmd)


if __name__ == "__main__":
    main()
