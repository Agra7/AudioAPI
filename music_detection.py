"""
Where in an audio file there is music, whether or not the song is in the database.

The dashboard shows the music that no fingerprint or lyrics match explained as "No Source/Reference",
to be named during review. The model is PANNs Cnn14_DecisionLevelMax (MIT), trained on Google's
AudioSet: it gives the chance of music in every 10 ms. Music under dialogue is found much better in
the audio after "Remove dialogue", which is what the dashboard sends when that option is on.

Install: pip install -r requirements-lyrics.txt (the model, 327 MB, is downloaded on first use).
"""
import os

import numpy as np

import lyric_detection

MODEL_FILE = "Cnn14_DecisionLevelMax.pth"
MODEL_URL = "https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1"
MODEL_SHA256 = "dd3b4043a87d4ec13df8082c0fcfee3fb5084151808e47e060987a95eabdd142"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", MODEL_FILE)
# panns_inference reads the names of its sound classes from this file, in this folder, when imported
LABELS_URL = "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
LABELS_SHA256 = "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429"
LABELS_PATH = os.path.join(os.path.expanduser("~"), "panns_data", "class_labels_indices.csv")

SAMPLE_RATE = 32000
BLOCK_SECONDS = 30      # audio is read and analysed in pieces, so memory use stays flat
MUSIC_CLASS = 137       # AudioSet's "Music"
# Tested on the test videos (music-detect-pilot): 0.3 found every known song and no dialogue-only part
THRESHOLD = float(os.getenv("MUSIC_THRESHOLD", "0.3"))
SMOOTH_SECONDS = 3      # the chance is averaged over this many seconds first
MAX_GAP_SECONDS = 3     # shorter pauses do not split a piece of music
MIN_SECONDS = 4         # shorter music (a jingle, a ring tone) is left out


class MusicDetectionUnavailable(Exception):
    """The extra packages are not installed."""


def detect_music(path):
    """The parts with music: [{"start": s, "end": s, "score": mean chance of music}], in seconds."""
    chances = lyric_detection._run(lambda device: _music_per_second(path, device))
    return music_parts(chances)


def music_parts(chances):
    smooth = np.convolve(chances, np.ones(SMOOTH_SECONDS) / SMOOTH_SECONDS, mode="same")
    parts, start = [], None
    for second, on in enumerate(list(smooth >= THRESHOLD) + [False]):
        if on and start is None:
            start = second
        elif not on and start is not None:
            if parts and start - parts[-1][1] <= MAX_GAP_SECONDS:
                parts[-1][1] = second
            else:
                parts.append([start, second])
            start = None
    return [{"start": s, "end": e, "score": round(float(np.mean(chances[s:e])), 2)}
            for s, e in parts if e - s >= MIN_SECONDS]


def _music_per_second(path, device):
    import librosa
    import soundfile as sf

    model = _model(device)
    seconds = []
    try:
        source = sf.SoundFile(path)
        blocks = (librosa.resample(block.mean(axis=1), orig_sr=source.samplerate, target_sr=SAMPLE_RATE)
                  for block in source.blocks(blocksize=source.samplerate * BLOCK_SECONDS, dtype="float32", always_2d=True))
    except RuntimeError:  # a format libsndfile cannot read: load it whole instead
        audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        blocks = (audio[i:i + SAMPLE_RATE * BLOCK_SECONDS] for i in range(0, len(audio), SAMPLE_RATE * BLOCK_SECONDS))

    for block in blocks:
        length = len(block)
        if length < SAMPLE_RATE:
            block = np.pad(block, (0, SAMPLE_RATE - length))
        frames = model.inference(block[None, :])[0][:, MUSIC_CLASS]  # 100 a second
        whole = int(np.ceil(length / SAMPLE_RATE))
        frames = np.pad(frames, (0, max(0, whole * 100 - len(frames))))[: whole * 100]
        seconds.extend(frames.reshape(whole, 100).mean(axis=1))
    return np.array(seconds)


def _download(url, path, sha256, what):
    if not os.path.exists(path):
        import requests

        os.makedirs(os.path.dirname(path), exist_ok=True)
        partial = path + ".part"
        print(f"Downloading {what}...")
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(partial, "wb") as f:
                for block in response.iter_content(1 << 20):
                    f.write(block)
        os.replace(partial, path)
    # The model is a Python pickle, which can run code when loaded: only accept the known file
    if lyric_detection._sha256(path) != sha256:
        raise RuntimeError(f"{path} is damaged or not the expected file. Delete it and try again.")


def _model(device):
    key = ("music", device)
    if key not in lyric_detection._models:
        _download(LABELS_URL, LABELS_PATH, LABELS_SHA256, "the sound class names")
        try:
            from panns_inference import SoundEventDetection
        except ImportError as e:
            raise MusicDetectionUnavailable("Run: pip install -r requirements-lyrics.txt") from e
        _download(MODEL_URL, MODEL_PATH, MODEL_SHA256, "the music detection model (327 MB)")
        lyric_detection._models[key] = SoundEventDetection(checkpoint_path=MODEL_PATH, device=device)
    return lyric_detection._models[key]
