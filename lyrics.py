"""Reference lyric lookup (LRCLIB) and helpers for storing lyrics with a song."""
import re
import unicodedata
from difflib import SequenceMatcher

import requests

LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
HEADERS = {"User-Agent": "lyrics-lookup/1.0"}

# Frequent words that rarely appear in the other language.
ID_WORDS = {
    "yang", "dan", "di", "ku", "aku", "kau", "kamu", "tak", "tidak", "ini", "itu", "untuk",
    "dengan", "dari", "cinta", "hati", "akan", "telah", "bila", "dalam", "kita", "jangan",
    "saat", "semua", "pernah", "selalu", "hanya", "ada", "bisa", "lagi", "sudah", "diriku",
}
EN_WORDS = {
    "the", "and", "you", "i", "to", "my", "me", "of", "it", "that", "your", "is", "in", "on",
    "we", "be", "for", "with", "this", "all", "but", "don't", "can't", "i'm", "what", "when",
    "are", "was", "never", "just",
}


def normalize(text):
    """Lowercase, strip accents and punctuation. Used for comparing titles."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    text = unicodedata.normalize("NFC", text)
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def similarity(a, b):
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def guess_language(text):
    """Return 'ja', 'id', 'en' or None when unsure."""
    if not text:
        return None
    if len(re.findall(r"[぀-ヿ]", text)) >= 10:
        return "ja"
    words = re.findall(r"[a-z']+", text.casefold())
    id_hits = sum(w in ID_WORDS for w in words)
    en_hits = sum(w in EN_WORDS for w in words)
    if max(id_hits, en_hits) < 3 or id_hits == en_hits:
        return None
    return "id" if id_hits > en_hits else "en"


def search_lyrics(title, artist="", duration=None, limit=5):
    """Search LRCLIB and return candidates, best match first."""
    queries = []
    if artist:
        queries.append({"track_name": title, "artist_name": artist})
        queries.append({"q": f"{title} {artist}"})
    else:
        queries.append({"track_name": title})

    items = []
    for params in queries:
        response = requests.get(LRCLIB_SEARCH_URL, params=params, headers=HEADERS, timeout=20)
        response.raise_for_status()
        items = response.json()
        if items:
            break

    candidates = []
    for item in items:
        plain = (item.get("plainLyrics") or "").strip()
        instrumental = bool(item.get("instrumental"))
        if not plain and not instrumental:
            continue

        title_score = similarity(title, item.get("trackName"))
        artist_score = similarity(artist, item.get("artistName")) if artist else 0.0
        if title_score < 0.5:
            continue

        score = 2 * title_score + artist_score
        if duration and item.get("duration"):
            score -= min(abs(duration - item["duration"]), 60) / 60

        candidates.append({
            "title": item.get("trackName"),
            "artist": item.get("artistName"),
            "duration": item.get("duration"),
            "instrumental": instrumental,
            "lyrics": plain,
            "synced_lyrics": (item.get("syncedLyrics") or "").strip() or None,
            "language": guess_language(plain),
            "source": f"lrclib:{item.get('id')}",
            "score": round(score, 3),
        })

    candidates.sort(key=lambda c: (c["score"], bool(c["synced_lyrics"])), reverse=True)
    return candidates[:limit]


def find_duplicate_song(conn, title, artist=""):
    """Return (id, title) of an active song with the same title and artist, or None."""
    # Existing rows use both "Artist - Title" and "Title - Artist".
    wanted = {normalize(f"{artist} {title}"), normalize(f"{title} {artist}")}
    with conn.cursor() as cursor:
        cursor.execute("SELECT szsongid, szsongtitle FROM cala_mdm_songs WHERE bactive = true")
        for song_id, existing in cursor.fetchall():
            if normalize(existing) in wanted:
                return song_id, existing
    return None


def insert_lyrics(cursor, song_id, lyrics, synced_lyrics, language, instrumental, source):
    cursor.execute(
        """
        INSERT INTO cala_mdm_song_lyrics
        (szsongid, szlyrics, szsyncedlyrics, szlanguage, binstrumental, szsource, created_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s, now(), now())
        """,
        (song_id, lyrics or None, synced_lyrics or None, language or None, instrumental, source or "manual"),
    )
