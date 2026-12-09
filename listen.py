"""Always-on Duskers listening: VAD splits the mic stream into speech segments."""

import argparse
import sys

import numpy as np
import sounddevice as sd

SR = 16000
BLOCK = int(0.03 * SR)          # 30 ms VAD block
SILENCE_END = 0.45              # end segment after this long quiet period
PRE_ROLL = 0.3                  # keep this much audio before speech starts
MIN_SEGMENT = 0.35              # discard segments shorter than this
MAX_SEGMENT = 20.0              # cut segments longer than this
SPEECH_RMS_MIN = 0.004          # quiet room ~0.0002, quietest real speech ~0.018; below this the model invents words
SPEECH_OVER_NOISE = 4.0         # a kept segment must also stand this far above the noise floor
SUSTAIN = 3                     # consecutive blocks over threshold to start speech
NOISE_A = 0.1                   # EMA weight of noise floor
THRESH_MULT = 2.0               # threshold = noise floor * mult
PRE_ROLL_BLOCKS = int(round(PRE_ROLL / BLOCK))
IDLE_KEEP = PRE_ROLL_BLOCKS + SUSTAIN + 2


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


class SpeechSegmenter:
    """VAD: feed audio blocks, get finished speech segments out."""

    def __init__(self, threshold=None):
        self.auto = threshold is None
        self.threshold = 0.0
        self.noise = 0.0
        self.on = False
        self.speech_start = 0
        self.seg_start = 0
        self.last_speech = 0
        self.audio = []
        self.above = 0
        self.quiet = 0
        self.block_index = 0

    def feed(self, audio):
        rms = _rms(audio)
        idx = self.block_index
        self.block_index += 1
        out = []
        if not self.on:
            if idx == 0:  # warm the floor from the first block, else threshold starts at 0 and false-triggers
                self.noise = rms
            if self.auto:
                self.threshold = self.noise * THRESH_MULT
            if rms <= self.threshold:  # track the floor on quiet blocks only, or speech lifts it
                self.noise = (1 - NOISE_A) * self.noise + NOISE_A * rms
            self.audio.append(audio)
            if len(self.audio) > IDLE_KEEP:
                del self.audio[:len(self.audio) - IDLE_KEEP]
            if rms > self.threshold:
                self.above += 1
                if self.above >= SUSTAIN:
                    self.on = True
                    self.speech_start = idx - (self.above - 1)
                    self.seg_start = max(0, self.speech_start - PRE_ROLL_BLOCKS)
                    while len(self.audio) > idx - self.seg_start + 1:
                        self.audio.pop(0)
                    self.last_speech = idx
            return out
        if (idx - self.seg_start + 1) * BLOCK / SR > MAX_SEGMENT:
            seg = np.concatenate(self.audio)
            if self._is_speech(seg):
                out.append(seg)
            self.on = False
            self.audio = [audio]
            self.above = 1
            self.speech_start = idx
            self.seg_start = max(0, idx - PRE_ROLL_BLOCKS)
            while len(self.audio) > idx - self.seg_start + 1:
                self.audio.pop(0)
            self.last_speech = idx
            return out
        self.audio.append(audio)
        if rms > self.threshold:
            self.quiet = 0
            self.last_speech = idx
        else:
            self.quiet += 1
            if self.quiet * BLOCK / SR >= SILENCE_END:
                dur = (self.last_speech - self.speech_start) * BLOCK / SR
                seg = np.concatenate(self.audio)
                self.on = False
                self.audio = []
                self.quiet = 0
                self.above = 0
                if dur >= MIN_SEGMENT and self._is_speech(seg):
                    out.append(seg)
        return out

    def _is_speech(self, seg):
        """Reject noise: the recognizer answers pure noise with words like 'สวัสดีครับ'."""
        return _rms(seg) >= max(SPEECH_RMS_MIN, SPEECH_OVER_NOISE * self.noise)

    def finish(self):
        self.on = False
        self.audio = []
        return []


def stream(device=None):
    """Yield speech segments (float32 mono 16kHz numpy arrays) from the microphone."""
    seg = SpeechSegmenter()
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=device) as mic:
        while True:
            data, _ = mic.read(BLOCK)  # BLOCK is already a frame count
            audio = np.asarray(data, dtype=np.float32).reshape(-1)
            for seg_out in seg.feed(audio):
                yield seg_out


def calibrate(duration=5.0):
    seg = SpeechSegmenter()
    n_blocks = max(1, int(duration / (BLOCK / SR)))
    peak = 0.0
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32") as mic:
        for _ in range(n_blocks):
            data, _ = mic.read(BLOCK)  # BLOCK is already a frame count
            audio = np.asarray(data, dtype=np.float32).reshape(-1)
            peak = max(peak, _rms(audio))
            seg.feed(audio)
    return peak, seg.threshold


def run_selftest():
    bad = 0

    def check(name, segs, want):
        nonlocal bad
        ok = len(segs) == want
        bad += not ok
        print("%s  %-24s -> %d segment(s) (want %d)" % ("OK " if ok else "FAIL", name, len(segs), want))

    def run(blocks, threshold):
        seg = SpeechSegmenter(threshold)
        out = []
        for b in blocks:
            out += seg.feed(b)
        out += seg.finish()
        return out

    z = lambda n: np.zeros(int(round(n * SR)), dtype=np.float32)
    t = lambda n, a=0.5: np.full(int(round(n * SR)), a, dtype=np.float32)
    Bsec = BLOCK / SR

    def blks(arr):
        n = max(1, int(len(arr) / BLOCK))
        return [arr[i * BLOCK:(i + 1) * BLOCK] for i in range(n)]

    check("silence", run(blks(z(3.0)), 0.0), 0)
    check("tone 1s", run(blks(z(1.5)) + blks(t(1.0)) + blks(z(2.0)), 0.05), 1)
    n_ramp = max(2, int(2.0 / Bsec))
    ramp = [t(1.0 / n_ramp, 0.05 + 0.45 * i / (n_ramp - 1)) for i in range(n_ramp)]
    check("ramp", run(ramp, 0.2), 0)
    check("tone 0.1s", run(blks(z(0.5)) + blks(t(0.1)) + blks(z(2.0)), 0.05), 0)

    # auto threshold (production mode, no fixed value): realistic floor -> tone -> silence = 1 segment
    # silence uses 0.0002, not 0, because a real room's noise floor is never zero
    quiet_room = lambda sec: [np.full(BLOCK, 0.0002, dtype=np.float32)] * int(round(sec / Bsec))
    tone = lambda sec: [np.full(BLOCK, 0.3, dtype=np.float32)] * int(round(sec / Bsec))
    check("auto tone 1s", run(quiet_room(1.5) + tone(1.0) + quiet_room(2.0), None), 1)

    # regression: a noise burst louder than the floor but far below speech must not become a
    # segment. The Thai model answers such clips with invented words ("สวัสดีครับ").
    level = lambda sec, amp: [np.full(BLOCK, amp, dtype=np.float32)] * int(round(sec / Bsec))
    check("noise burst 0.001", run(quiet_room(1.5) + level(1.0, 0.001) + quiet_room(2.0), None), 0)
    check("noise burst 0.003", run(quiet_room(1.5) + level(1.0, 0.003) + quiet_room(2.0), None), 0)
    check("quiet speech 0.02", run(quiet_room(1.5) + level(1.0, 0.02) + quiet_room(2.0), None), 1)

    # regression: stream()/calibrate() must ask for BLOCK frames (480), not BLOCK*SR (7,680,000)
    import itertools

    LOUD = np.full(BLOCK, 0.5, dtype=np.float32)
    QUIET = np.zeros(BLOCK, dtype=np.float32)

    class FakeInputStream:
        blocks = []
        reads = []

        def __init__(self, *a, **kw):
            FakeInputStream.reads = []
            self.blocks = list(FakeInputStream.blocks)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n):
            FakeInputStream.reads.append(n)
            if not self.blocks:
                raise StopIteration
            return self.blocks.pop(0), False

    real_input = sd.InputStream
    sd.InputStream = FakeInputStream
    try:
        # auto threshold (production mode): silence, then loud enough to trigger, then a quiet tail
        FakeInputStream.blocks = [QUIET] * 10 + [LOUD] * 20 + [QUIET] * 30
        segs = list(itertools.islice(stream(device=None), 1))
        stream_reads = list(FakeInputStream.reads)
        seg_dur = len(segs[0]) / SR if segs else 0.0

        FakeInputStream.blocks = [QUIET] * 15
        calibrate(duration=0.3)
        calib_reads = list(FakeInputStream.reads)
    finally:
        sd.InputStream = real_input

    ok = (len(segs) == 1 and stream_reads
          and all(n == BLOCK for n in stream_reads) and 0.2 <= seg_dur <= 5.0)
    bad += not ok
    print("%s  fake stream read(n)=%s seg=%.1fs (want n=%d, seg<5s)"
          % ("OK " if ok else "FAIL", stream_reads[0] if stream_reads else "none", seg_dur, BLOCK))
    ok = bool(calib_reads) and all(n == BLOCK for n in calib_reads)
    bad += not ok
    print("%s  fake calibrate read(n)=%s (want n=%d)"
          % ("OK " if ok else "FAIL", calib_reads[0] if calib_reads else "none", BLOCK))

    print("selftest: %s" % ("FAILED" if bad else "passed"))
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return
    if args.calibrate:
        peak, threshold = calibrate()
        print("calibrate: peak_rms=%.5f threshold=%.5f" % (peak, threshold))
        return


if __name__ == "__main__":
    main()
