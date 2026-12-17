"""Lyric detection: transcription and matching with stored lyrics.

The AI packages (requirements-lyrics.txt) are imported only when first used, so the
fingerprint API keeps working on a machine without them.

Settings (environment variables, all optional):
  LYRICS_DEVICE       auto | cuda | cpu   (default auto)
  LYRICS_MODEL        Whisper model name  (default small)
  LYRICS_CPU_THREADS  threads on CPU      (default 4; more was slower in our tests)
"""
import os
import re
import threading
import unicodedata

import numpy as np

LANGUAGES = {"id": ["id"], "en": ["en"], "both": ["id", "en"]}

LINE_THRESHOLD = 80   # how closely a lyric line must match the transcript (0-100)
MIN_LINES = 3         # wrong songs matched at most 2 lines in our tests
SURE_LINES = 5        # fewer than this is reported as "check"
MAX_GAP = 60          # seconds without a matching line before it counts as a new occurrence
WINDOW_CHARS = 200    # size of the sliding text window lines are compared with

WHISPER_SR = 16000
WINDOW_SECONDS = 30   # Whisper's own window length
STEP_SECONDS = 25     # windows overlap, so a line cut at the end of one is whole in the next
BATCH_SIZE = 8        # windows transcribed at once on the GPU; 16 was not faster

LABEL = re.compile(
    r"^\s*(\[[^\]]*\]|(?:intro|verse|chorus|pre-?chorus|bridge|outro|reff?|hook|interlude)\s*\d*\s*:)\s*", re.I
)

# One heavy task at a time: the models share the GPU.
_lock = threading.Lock()
_models = {}


class LyricDetectionUnavailable(RuntimeError):
    """The optional packages are not installed."""


# ---------------------------------------------------------------- models

def _device():
    wanted = os.getenv("LYRICS_DEVICE", "auto").lower()
    if _models.get("force_cpu") or wanted == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError as e:
        raise LyricDetectionUnavailable("Run: pip install -r requirements-lyrics.txt") from e
    if torch.cuda.is_available():
        if os.name == "nt":
            # Whisper uses the CUDA libraries that come with torch.
            lib = os.path.join(os.path.dirname(torch.__file__), "lib")
            if lib not in os.environ["PATH"]:
                os.add_dll_directory(lib)
                os.environ["PATH"] = lib + os.pathsep + os.environ["PATH"]
        return "cuda"
    return "cpu"


def _run(task):
    """Run task(device); when the GPU fails (e.g. its memory is full) retry on the CPU."""
    with _lock:
        device = _device()
        try:
            return task(device)
        except RuntimeError as e:
            if device != "cuda":
                raise
            print(f"GPU failed ({e}); retrying on CPU")
            _models.clear()
            _free_gpu()
            return task("cpu")


def _free_gpu():
    import gc
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _whisper(device):
    key = ("whisper", device)
    if key not in _models:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise LyricDetectionUnavailable("Run: pip install -r requirements-lyrics.txt") from e
        _models[key] = WhisperModel(
            os.getenv("LYRICS_MODEL", "small"),
            device=device,
            compute_type="int8_float16" if device == "cuda" else "int8",
            cpu_threads=int(os.getenv("LYRICS_CPU_THREADS", "4")),
        )
    return _models[key]


# ---------------------------------------------------------------- transcription

def transcribe(path, language):
    """Return [{'start', 'end', 'text'}] for the sung or spoken words in the file."""
    def task(device):
        model = _whisper(device)
        if device == "cuda":
            segments = _transcribe_batched(model, path, language)
        else:
            segments, _ = model.transcribe(
                path,
                language=language,
                vad_filter=False,  # the speech filter removes singing
                condition_on_previous_text=False,
            )
        return [
            {"start": round(s.start, 1), "end": round(s.end, 1), "text": s.text.strip()}
            for s in segments if s.text.strip()
        ]

    return _run(task)


def _transcribe_batched(model, path, language):
    """Transcribe several windows at once: 2-4 times faster on a GPU, with the same songs found."""
    from faster_whisper import BatchedInferencePipeline, decode_audio

    audio = decode_audio(path, sampling_rate=WHISPER_SR)
    duration = len(audio) / WHISPER_SR
    if not duration:
        return []

    windows, start = [], 0
    while True:
        windows.append({"start": start, "end": min(start + WINDOW_SECONDS, duration)})
        if start + WINDOW_SECONDS >= duration:
            break
        start += STEP_SECONDS

    # faster-whisper refuses windows that are longer in total than the audio, so add silence at the end.
    total = int(sum(w["end"] - w["start"] for w in windows) + 1) * WHISPER_SR
    audio = np.pad(audio, (0, max(0, total - len(audio))))

    segments, _ = BatchedInferencePipeline(model).transcribe(
        audio,
        language=language,
        clip_timestamps=windows,
        batch_size=BATCH_SIZE,
        without_timestamps=False,
        condition_on_previous_text=False,
    )
    return sorted(segments, key=lambda s: s.start)


# ---------------------------------------------------------------- matching

def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").casefold().replace("'", "").replace("’", "")
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def lyric_lines(lyrics):
    """Unique lines worth comparing. Section labels such as [Chorus] and very short lines are skipped."""
    lines = (normalize(LABEL.sub("", line)) for line in (lyrics or "").splitlines())
    return list(dict.fromkeys(l for l in lines if len(l.split()) >= 3 and len(l) >= 12))


def _windows(segments):
    """For every segment: text from that segment on (about WINDOW_CHARS), and where each segment starts in it."""
    texts = [normalize(s["text"]) for s in segments]
    windows = []
    for first in range(len(texts)):
        text, starts = "", []
        for index in range(first, len(texts)):
            if text:
                text += " "
            starts.append((len(text), index))
            text += texts[index]
            if len(text) >= WINDOW_CHARS:
                break
        windows.append((text, starts))
    return windows


def _segments_of(line, text, starts):
    """First and last segment in which the line was heard."""
    from rapidfuzz import fuzz

    place = fuzz.partial_ratio_alignment(line, text)
    bounds = [offset for offset, _ in starts[1:]] + [len(text)]
    covered = [
        (min(end, place.dest_end) - max(offset, place.dest_start), index)
        for (offset, index), end in zip(starts, bounds)
    ]
    # A few letters that spill into a neighbouring segment do not count
    used = [index for size, index in covered if size >= 0.25 * len(line)] or [max(covered)[1]]
    return used[0], used[-1]


def find_songs(segments, songs):
    """
    Find stored lyrics in a transcript.
    songs: [(id, title, lyrics)]. Returns one candidate per song and per place it was heard.
    """
    from rapidfuzz import fuzz, process

    windows = _windows(segments)
    if not windows:
        return []

    lines = [(number, line) for number, song in enumerate(songs) for line in lyric_lines(song[2])]
    if not lines:
        return []
    totals = {}
    for number, _ in lines:
        totals[number] = totals.get(number, 0) + 1

    scores = process.cdist(
        [line for _, line in lines], [text for text, _ in windows],
        scorer=fuzz.partial_ratio, score_cutoff=LINE_THRESHOLD, dtype=np.uint8, workers=-1,
    )

    hits = {}  # song number -> {(line, first segment, last segment)}
    for row, column in zip(*np.nonzero(scores)):
        number, line = lines[row]
        text, starts = windows[column]
        if len(line) > len(text):
            continue  # a line longer than the text cannot have been heard in full
        hits.setdefault(number, set()).add((line, *_segments_of(line, text, starts)))

    candidates = []
    for number, found in hits.items():
        groups = []
        for line, first, last in sorted(found, key=lambda h: segments[h[1]]["start"]):
            start, end = segments[first]["start"], segments[last]["end"]
            if groups and start - groups[-1]["end"] <= MAX_GAP:
                groups[-1]["end"] = max(groups[-1]["end"], end)
                groups[-1]["lines"].add(line)
            else:
                groups.append({"start": start, "end": end, "lines": {line}})

        song_id, title, _ = songs[number]
        for group in groups:
            if len(group["lines"]) >= MIN_LINES:
                candidates.append({
                    "song_id": song_id,
                    "song": title,
                    "start_time": group["start"],
                    "end_time": group["end"],
                    "lines": group["lines"],
                    "lines_total": totals[number],
                })
    return candidates


def _overlaps(a, b):
    shared = min(a["end_time"], b["end_time"]) - max(a["start_time"], b["start_time"])
    shortest = min(a["end_time"] - a["start_time"], b["end_time"] - b["start_time"])
    return shared > 0.5 * max(shortest, 0.1)


def _same_lyrics(candidate, other):
    from rapidfuzz import fuzz

    shared = sum(any(fuzz.ratio(a, b) >= LINE_THRESHOLD for b in other["lines"]) for a in candidate["lines"])
    return shared >= 0.6 * len(candidate["lines"])


def resolve(candidates):
    """Keep the best song per place; songs with the same lyrics (original, covers) are listed together."""
    accepted = []
    for candidate in sorted(candidates, key=lambda c: (-len(c["lines"]), c["start_time"])):
        rivals = [a for a in accepted if _overlaps(candidate, a)]
        if any(candidate["song_id"] == a["song_id"] for a in rivals):
            continue  # same song, heard again in the other language pass
        twin = next((a for a in rivals if _same_lyrics(candidate, a)), None)
        if twin:
            if candidate["song"] not in [twin["song"], *twin["versions"]]:
                twin["versions"].append(candidate["song"])
        elif all(len(candidate["lines"]) >= 0.7 * len(a["lines"]) for a in rivals):
            accepted.append({**candidate, "versions": []})

    results = []
    for a in sorted(accepted, key=lambda c: c["start_time"]):
        count = len(a["lines"])
        results.append({
            "song": a["song"],
            "versions": a["versions"],
            "start_time": a["start_time"],
            "end_time": a["end_time"],
            "lines_matched": count,
            "lines_total": a["lines_total"],
            "status": "match" if count >= SURE_LINES else "check",
        })
    return results


def load_songs(conn):
    with conn.cursor() as cursor:
        cursor.execute(
            """
            SELECT s.szsongid, s.szsongtitle, l.szlyrics
            FROM cala_mdm_song_lyrics l
            JOIN cala_mdm_songs s ON s.szsongid = l.szsongid
            WHERE s.bactive = true AND l.szlyrics IS NOT NULL
            """
        )
        return cursor.fetchall()


def detect(path, songs, language="id"):
    """Transcribe the file and match it. Returns (results, transcripts per language)."""
    candidates, transcripts = [], []
    for code in LANGUAGES[language]:
        segments = transcribe(path, code)
        transcripts.append({"language": code, "segments": segments})
        candidates += find_songs(segments, songs)
    return resolve(candidates), transcripts
