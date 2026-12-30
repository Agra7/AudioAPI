import os
import sys
import tempfile
import json
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
import psycopg2
from dotenv import load_dotenv
from typing import Optional, List
from pydantic import BaseModel

# Progress messages contain symbols that a redirected Windows console cannot encode
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# Load environment variables
load_dotenv()

# Assume your combined code is in a file named 'song_recognizer.py'
from SearchMultipleSongCloud import connect_to_db, recognize_from_supabase, format_time_position
from lyrics import find_duplicate_song, guess_language, insert_lyrics, search_lyrics
import lyric_detection
import music_detection

app = FastAPI(title="Song Recognition API", description="API for recognizing songs from audio files")

# No CORS: browsers never call this API directly. The dashboard calls it from the
# server, so it only needs to listen on 127.0.0.1 (see API_HOST at the bottom).

# Largest audio file /recognize accepts. Videos become 192 kbps MP3 (about 1.4 MB a
# minute), so 500 MB is about 6 hours of audio.
MAX_AUDIO_MB = int(os.getenv("MAX_AUDIO_MB", "500"))

# Processes that fingerprint one video at the same time. Each queue worker uses this
# many, so keep (queue workers x this) at or below the server's vCPU count.
FINGERPRINT_PROCESSES = int(os.getenv("FINGERPRINT_PROCESSES", "4"))

# A song whose fingerprints match below min_confidence but far better than any other song's is
# "Uncertain": shown for review instead of left out. Measured on the test videos (music-detect-pilot):
# random songs scored at most 23 in a segment and at most 1.7x the next song; a radio song under
# cooking noise scored 24, 3x the next song.
UNCERTAIN_MIN_SCORE = 15
UNCERTAIN_LEAD = 2.5           # times the score of the next best song in that segment
UNCERTAIN_PAIR_SCORE = 20      # or two segments in a row agree on the song's offset, together this much
UNCERTAIN_OFFSET_TOLERANCE = 0.5

# Response models
class SingleSongResult(BaseModel):
    song: str
    position: str
    confidence: float

class UncertainResult(BaseModel):
    song: str
    position: str
    confidence: float   # the score, below min_confidence
    runner_up: float    # the next best song's score in the same segment

class RecognitionResponse(BaseModel):
    results: List[SingleSongResult]
    uncertain: List[UncertainResult] = []

class HealthResponse(BaseModel):
    status: str
    database: Optional[str] = None
    error: Optional[str] = None


def recognize_single_song_supabase(conn, file_path, min_confidence=5):
    result = recognize_from_supabase(conn, file_path)
    if not result:
        return None

    song_name, confidence, offset = result
    if confidence < min_confidence:
        return None

    return {
        "song": song_name,
        "position": format_time_position(offset),
        "offset": offset,
        "confidence": float(confidence),
    }

def recognize_multiple_songs_supabase(conn, file_path, segment_duration=20, min_confidence=10, overlap=5,
                                      uncertain_out=None):
    """
    Optimized for Supabase with memory-efficient processing and multiprocessing.
    Uncertain songs (see UNCERTAIN_MIN_SCORE) are added to uncertain_out when a list is given.
    """
    import librosa
    import time
    from collections import defaultdict
    import multiprocessing
    
    start_time = time.time()
    
    print("=== Multiple Song Detection (Optimized) ===")
    
    # Load audio
    y, sr = librosa.load(file_path, sr=None)
    total_duration = librosa.get_duration(y=y, sr=sr)
    
    print(f"Duration: {total_duration:.1f}s | Segments: {segment_duration}s | Overlap: {overlap}s")
    
    # PHASE 1: Generate ALL fingerprints (with multiprocessing)
    print(f"\n[Phase 1] Generating fingerprints (parallel)...")
    phase1_start = time.time()
    
    # Prepare segment arguments for multiprocessing
    segment_args = []
    current_pos = 0
    
    while current_pos < total_duration:
        remaining = total_duration - current_pos
        if remaining < 5:
            break
        
        actual_duration = min(segment_duration, remaining)
        segment_args.append((file_path, current_pos, actual_duration))
        current_pos += segment_duration - overlap
    
    # Process segments in parallel (FINGERPRINT_PROCESSES, 4 by default).
    # "spawn" starts fresh processes, as Windows always does: on Linux the default
    # copies the running API, which can hang once Whisper has used the GPU.
    with multiprocessing.get_context("spawn").Pool(processes=FINGERPRINT_PROCESSES) as pool:
        fps_results = pool.map(process_segment_helper, segment_args)
    
    # Build segments list with results
    segments = []
    for i, (file_path, pos, dur) in enumerate(segment_args):
        fps = fps_results[i]
        if fps:
            segments.append({
                'position': pos,
                'duration': dur,
                'fingerprints': fps
            })
    
    phase1_time = time.time() - phase1_start
    print(f"  ✓ Generated fingerprints for {len(segments)} segments in {phase1_time:.1f}s")
    
    if not segments:
        return []
    
    # PHASE 2: Single large database query for ALL segments
    print(f"\n[Phase 2] Querying database (single batch)...")
    phase2_start = time.time()
    
    # Collect ALL hashes from ALL segments
    all_hashes = set()
    segment_map = {}  # segment_idx -> {hash -> [times]}
    
    for seg_idx, seg in enumerate(segments):
        segment_map[seg_idx] = defaultdict(list)
        for fp_hash, fp_time in seg['fingerprints']:
            hash_str = str(fp_hash)
            all_hashes.add(hash_str)
            segment_map[seg_idx][hash_str].append(fp_time)
    
    print(f"  Querying {len(all_hashes)} unique hashes...")
    
    cursor = conn.cursor()
    query_hashes = list(all_hashes)
    sql = """
        SELECT f."intHash", s."szsongtitle", f."offSetTime"
        FROM public."CALA_MDM_FINGERPRINTS" AS f
        JOIN public."cala_mdm_songs" AS s ON s."szsongid" = f."szSongID"
        WHERE f."intHash" = ANY(%s::bigint[])
            AND s."bactive" = true
    """
    
    cursor.execute(sql, (query_hashes,))
    db_matches = cursor.fetchall()
    cursor.close()
    
    phase2_time = time.time() - phase2_start
    print(f"  ✓ Got {len(db_matches)} matches in {phase2_time:.1f}s")
    
    # PHASE 3: Process matches with MEMORY-EFFICIENT approach
    print(f"\n[Phase 3] Processing matches (memory-efficient)...")
    phase3_start = time.time()
    
    # Build a hash lookup dictionary (more memory efficient than arrays for this case)
    hash_lookup = defaultdict(list)
    for db_hash, song_name, db_time in db_matches:
        hash_lookup[str(db_hash)].append((song_name, float(db_time)))
    
    print(f"  Built lookup table with {len(hash_lookup)} unique hashes")
    print(f"\n  A song is detected in a segment with a score (fingerprints that match in time) of at least "
          f"{min_confidence}, or found over the whole video with at least {min_confidence * 2}.")
    print(f"  Best scores in each segment (✓ = enough to be detected):")
    
    # First pass: collect ALL candidate matches across all segments
    all_candidates = defaultdict(lambda: defaultdict(int))
    segment_peaks = defaultdict(list)  # song -> [(offset, score)], the best offset in each segment
    segment_best = []  # per segment: [(score, song, offset)], best first, for the uncertain songs
    
    for seg_idx, seg in enumerate(segments):
        hash_to_times = segment_map[seg_idx]
        segment_matches = defaultdict(int)
        
        for hash_str, query_times in hash_to_times.items():
            # Quick lookup instead of array mask
            if hash_str not in hash_lookup:
                continue
            
            matches = hash_lookup[hash_str]
            
            # Process each query time
            for qt in query_times:
                for song_name, db_time in matches:
                    offset_in_song = db_time - qt
                    canonical_offset = round(offset_in_song - seg['position'], 1)
                    segment_matches[(song_name, canonical_offset)] += 1
        
        # Add to global consensus
        for (song, offset), score in segment_matches.items():
            all_candidates[song][offset] += score
        
        best_in_segment = {}
        for (song, offset), score in segment_matches.items():
            if song not in best_in_segment or score > best_in_segment[song][1]:
                best_in_segment[song] = (offset, score)
        segment_scores = []
        for song, (offset, _) in best_in_segment.items():
            score = sum(segment_matches.get((song, round(offset + step / 10, 1)), 0) for step in range(-2, 3))
            segment_peaks[song].append((offset, score))
            segment_scores.append((score, song, offset))

        # One line per segment: its three best songs, so a song that was missed shows how close it came
        segment_scores.sort(reverse=True)
        segment_best.append(segment_scores[:3])
        span = f"{format_time_position(seg['position'])}-{format_time_position(seg['position'] + seg['duration'])}"
        if segment_scores:
            mark = "✓" if segment_scores[0][0] >= min_confidence else "✗"
            best = " | ".join(f"{song[:40]}: {score}" for score, song, _ in segment_scores[:3])
            print(f"  Seg {seg_idx:3d} {span:>13}  {mark} {best}")
        else:
            print(f"  Seg {seg_idx:3d} {span:>13}  ✗ no matching fingerprints")
    
    # Find the offsets of each song. A song that is played again later in the video
    # has a different offset there, so one song can have several.
    song_offsets = defaultdict(list)
    MIN_GLOBAL_SCORE = min_confidence * 2
    OFFSET_TOLERANCE = 5
    
    global_scores = []
    for song, offsets in all_candidates.items():
        if offsets:
            best_offset = max(offsets.items(), key=lambda x: x[1])
            global_scores.append((best_offset[1], song, best_offset[0]))
            if best_offset[1] >= MIN_GLOBAL_SCORE:
                song_offsets[song].append(best_offset[0])

    global_scores.sort(reverse=True)
    print(f"\n  Best scores over the whole video (✓ = at least {MIN_GLOBAL_SCORE}):")
    for score, song, offset in global_scores[:5]:
        mark = "✓" if score >= MIN_GLOBAL_SCORE else "✗"
        print(f"    {mark} {song[:50]}: {score} (song offset {offset:.1f}s)")
    
    for song, peaks in segment_peaks.items():
        for offset, _ in sorted(peaks, key=lambda x: x[1], reverse=True):
            if any(abs(offset - known) < OFFSET_TOLERANCE for known in song_offsets.get(song, ())):
                continue
            # Random matches do not agree on one offset, so their score stays far below the minimum
            score = sum(s for o, s in peaks if abs(o - offset) <= 1)
            if score >= min_confidence:
                song_offsets[song].append(offset)
                print(f"  ✓ Also played: '{song[:40]}': offset {offset:.1f}s (score: {score})")
    
    # Offsets by whole second, so that each match is compared only with the offsets near it
    nearby_offsets = defaultdict(list)
    for song, offsets in song_offsets.items():
        for offset in offsets:
            for second in range(int(offset) - OFFSET_TOLERANCE - 1, int(offset) + OFFSET_TOLERANCE + 2):
                nearby_offsets[(song, second)].append(offset)
    
    # Second pass: re-evaluate each segment using consensus offset
    detected_songs = []
    
    for seg_idx, seg in enumerate(segments):
        hash_to_times = segment_map[seg_idx]
        segment_matches = {}
        
        for hash_str, query_times in hash_to_times.items():
            if hash_str not in hash_lookup:
                continue
            
            matches = hash_lookup[hash_str]
            
            for qt in query_times:
                for song_name, db_time in matches:
                    if song_name not in song_offsets:
                        continue
                    
                    offset_in_song = db_time - qt
                    canonical_offset = round(offset_in_song - seg['position'], 1)
                    
                    for offset in nearby_offsets.get((song_name, int(canonical_offset)), ()):
                        if abs(canonical_offset - offset) >= OFFSET_TOLERANCE:
                            continue
                        
                        key = (song_name, offset)
                        if key not in segment_matches:
                            segment_matches[key] = {
                                'score': 0,
                                'earliest': qt,
                                'latest': qt,
                                'match_times': []  # Store all match timestamps
                            }
                        segment_matches[key]['score'] += 1
                        segment_matches[key]['earliest'] = min(segment_matches[key]['earliest'], qt)
                        segment_matches[key]['latest'] = max(segment_matches[key]['latest'], qt)
                        segment_matches[key]['match_times'].append(qt)
        
        if segment_matches:
            (song, offset), match_data = max(segment_matches.items(), key=lambda x: x[1]['score'])
            if match_data['score'] < min_confidence:
                print(f"  Seg {seg_idx:2d}: '{song[:40]}' score {match_data['score']}, below {min_confidence}: not counted")
            
            if match_data['score'] >= min_confidence:
                # Collect all match timestamps for boundary clustering
                match_times = match_data.get('match_times', [])
                
                if match_times:
                    # Sort timestamps
                    match_times.sort()
                    
                    # Find the actual start/end using clustering
                    # Group matches that are close together (within 2 seconds)
                    clusters = []
                    current_cluster = [match_times[0]]
                    
                    for t in match_times[1:]:
                        if t - current_cluster[-1] < 2.0:  # Within 2 seconds
                            current_cluster.append(t)
                        else:
                            clusters.append(current_cluster)
                            current_cluster = [t]
                    clusters.append(current_cluster)
                    
                    # Find the largest cluster (most continuous matches)
                    largest_cluster = max(clusters, key=len)
                    
                    # Use the cluster boundaries with a small buffer
                    cluster_start = largest_cluster[0]
                    cluster_end = largest_cluster[-1]
                    
                    # Add small buffer for natural song boundaries (0.5s on each side)
                    actual_start = seg['position'] + max(0, cluster_start - 0.5)
                    actual_end = seg['position'] + min(seg['duration'], cluster_end + 0.5)
                else:
                    # Fallback to earliest/latest if no match_times
                    actual_start = seg['position'] + match_data['earliest']
                    actual_end = seg['position'] + match_data['latest']
                
                song_offset = seg['position'] + offset
                
                detected_songs.append({
                    'song': song,
                    'start_time': round(actual_start, 1),
                    'end_time': round(actual_end, 1),
                    'song_offset': song_offset,
                    'confidence': match_data['score']
                })
                
                duration = actual_end - actual_start
                print(f"  Seg {seg_idx:2d}: Video {actual_start:.0f}-{actual_end:.0f}s ({duration:.1f}s) → Song offset {song_offset:.1f}s (score: {match_data['score']})")
    
    phase3_time = time.time() - phase3_start
    print(f"  ✓ Found {len(detected_songs)} song segments in {phase3_time:.1f}s")
    
    # Trim overlapping segments
    if detected_songs:
        detected_songs.sort(key=lambda x: x['start_time'])
        GAP_SECONDS = 0.1
        
        for i in range(len(detected_songs) - 1):
            current = detected_songs[i]
            next_song = detected_songs[i + 1]
            
            if current['end_time'] >= next_song['start_time'] - GAP_SECONDS:
                old_end = current['end_time']
                current['end_time'] = round(next_song['start_time'] - GAP_SECONDS, 1)
                print(f"   Trimmed '{current['song'][:40]}...' from {old_end:.1f}s to {current['end_time']:.1f}s")
    
    # PHASE 4: Merge adjacent detections
    print(f"\n[Phase 4] Merging adjacent detections...")
    merged = []
    if detected_songs:
        sorted_songs = sorted(detected_songs, key=lambda x: x['start_time'])
        merged.append(sorted_songs[0])
        
        for song in sorted_songs[1:]:
            prev = merged[-1]
            
            if song['song'] != prev['song']:
                merged.append(song)
                continue
            
            time_gap = song['start_time'] - prev['end_time']
            video_time_diff = song['start_time'] - prev['start_time']
            song_offset_diff = song.get('song_offset', 0) - prev.get('song_offset', 0)
            offset_progression_error = abs(song_offset_diff - video_time_diff)
            
            # Without a pause it is one playback, even if the video jumps to another part of the song
            should_merge = time_gap < 2 or (time_gap < 30 and offset_progression_error < 15)
            
            if should_merge:
                prev['end_time'] = max(prev['end_time'], song['end_time'])
                prev['confidence'] = max(prev['confidence'], song['confidence'])
                print(f"  ↳ Merged: {song['song'][:30]}... (gap: {time_gap:.1f}s)")
            else:
                merged.append(song)
    
    uncertain = find_uncertain_songs(segments, segment_best, segment_map, hash_lookup, merged, min_confidence)
    if uncertain_out is not None:
        uncertain_out.extend(uncertain)

    total_time = time.time() - start_time
    
    print(f"\n📊 Performance Summary:")
    print(f"  • Phase 1 (Fingerprints): {phase1_time:.1f}s")
    print(f"  • Phase 2 (Database):     {phase2_time:.1f}s")
    print(f"  • Phase 3 (Processing):   {phase3_time:.1f}s")
    print(f"  • Total time:             {total_time:.1f}s")
    print(f"  • Raw detections:         {len(detected_songs)}")
    print(f"  • After merging:          {len(merged)}")
    
    if merged:
        print(f"\n🎵 Detected songs:")
        for song in merged:
            print(f"  {format_time_position(song['start_time'])} - {format_time_position(song['end_time'])}  "
                  f"{song['song']}  (confidence {song['confidence']})")
    else:
        print("\n⚠️  WARNING: No songs detected above confidence threshold")
        print(f"   Try lowering min_confidence (current: {min_confidence})")
        if global_scores:
            score, song, _ = global_scores[0]
            print(f"   Closest: '{song}' with a score of {score} over the whole video "
                  f"(needs {MIN_GLOBAL_SCORE}, or {min_confidence} in one segment)")
    if uncertain:
        print(f"\n❔ Uncertain (below {min_confidence}, but far ahead of other songs; shown for review):")
        for song in uncertain:
            print(f"  {format_time_position(song['start_time'])} - {format_time_position(song['end_time'])}  "
                  f"{song['song']}  (score {song['confidence']}, next song {song['runner_up']})")
    
    return merged


def find_uncertain_songs(segments, segment_best, segment_map, hash_lookup, detected, min_confidence):
    """
    Songs below min_confidence that stand out in segments no detected song covers: the best song of a
    segment with UNCERTAIN_MIN_SCORE and UNCERTAIN_LEAD times the next song's score, or a song that two
    segments in a row find at the same offset (random matches do not agree on an offset).
    """
    def covered(seg):
        start, end = seg['position'], seg['position'] + seg['duration']
        inside = sum(max(0, min(end, d['end_time']) - max(start, d['start_time'])) for d in detected)
        return inside > seg['duration'] / 2

    free = [i for i, seg in enumerate(segments) if not covered(seg) and segment_best[i]]
    found = {}  # segment index -> (song, offset, score, runner_up)
    for i in free:
        best = segment_best[i]
        score, song, offset = best[0]
        runner_up = best[1][0] if len(best) > 1 else 0
        if score < min_confidence and score >= UNCERTAIN_MIN_SCORE and score >= UNCERTAIN_LEAD * max(runner_up, 1):
            found[i] = (song, offset, score, runner_up)
    for i in free:
        if i + 1 not in free:
            continue
        for score, song, offset in segment_best[i]:
            for next_score, next_song, next_offset in segment_best[i + 1]:
                same = next_song == song and abs(next_offset - offset) <= UNCERTAIN_OFFSET_TOLERANCE
                if same and score + next_score >= UNCERTAIN_PAIR_SCORE and max(score, next_score) < min_confidence:
                    for j, s in ((i, score), (i + 1, next_score)):
                        if j not in found or found[j][2] < s:
                            others = [b[0] for b in segment_best[j] if b[1] != song]
                            found[j] = (song, offset, s, others[0] if others else 0)

    uncertain = []
    for i in sorted(found):
        song, offset, score, runner_up = found[i]
        seg = segments[i]
        # When the song is heard: its matching fingerprints at this offset
        times = [qt for hash_str, query_times in segment_map[i].items() for qt in query_times
                 for name, db_time in hash_lookup.get(hash_str, ())
                 if name == song and abs(db_time - qt - seg['position'] - offset) <= 0.2]
        start = seg['position'] + (min(times) if times else 0)
        end = seg['position'] + (max(times) if times else seg['duration'])
        last = uncertain[-1] if uncertain else None
        if last and last['song'] == song and abs(last['offset'] - offset) <= 1 and start <= last['end_time'] + segment_gap(segments):
            last['end_time'] = round(max(last['end_time'], end), 1)
            if score > last['confidence']:
                last['confidence'], last['runner_up'] = score, runner_up
        else:
            uncertain.append({'song': song, 'start_time': round(start, 1), 'end_time': round(end, 1),
                              'offset': offset, 'confidence': score, 'runner_up': runner_up})
    return uncertain


def segment_gap(segments):
    """How far apart two uncertain parts of one playback can be: about one segment."""
    return segments[0]['duration'] if segments else 30


# Helper function for multiprocessing (must be at module level)
def process_segment_helper(args):
    """
    Helper function for multiprocessing.
    Must be defined at module level (not inside a class or function).
    """
    file_path, start_time, duration = args
    from SearchMultipleSongCloud import fingerprint_song
    return fingerprint_song(file_path, start_time, duration)

@app.post("/recognize", response_model=RecognitionResponse)
async def recognize(
    audio_file: UploadFile = File(..., description="Audio file to recognize"),
    mode: str = Form(default="single", description="Recognition mode: 'single' or 'multiple'"),
    segment_duration: int = Form(default=20, description="Duration of each segment for multiple song detection"),  # REDUCED from 30
    min_confidence: int = Form(default=100, description="Minimum confidence score for detection"),  # INCREASED from 5
    overlap: int = Form(default=5, description="Overlap between segments in seconds")  # REDUCED from 5
):
    """
    Recognize songs from an uploaded audio file.
    """
    
    # Validate parameters BEFORE processing
    if segment_duration <= overlap:
        raise HTTPException(status_code=400, detail="segment_duration must be greater than overlap")
    
    if segment_duration > 60:
        raise HTTPException(status_code=400, detail="segment_duration too large (max 60 seconds)")
    
    # Validate file
    if not audio_file.filename:
        raise HTTPException(status_code=400, detail="No selected file")
    
    # Check file size
    content = await audio_file.read()
    if len(content) > MAX_AUDIO_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large. Maximum size is {MAX_AUDIO_MB}MB")

    # Establish database connection
    conn = connect_to_db()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")

    # Save the uploaded file to a temporary location
    temp_path = None
    try:
        # A unique name, so two uploads with the same file name cannot overwrite each other
        suffix = os.path.splitext(audio_file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name

        results = None
        uncertain = []
        if mode == "single":
            result = recognize_single_song_supabase(conn, temp_path, min_confidence=min_confidence/20)
            if result:
                results = [result]
        elif mode == "multiple":
            # Check audio duration first
            import librosa
            y, sr = librosa.load(temp_path, sr=None)
            duration = librosa.get_duration(y=y, sr=sr)
            
            # Limit to 10 minutes to prevent memory issues
            # if duration > 1800:
            #   raise HTTPException(status_code=400, detail="Audio too long (max 30 minutes for multiple mode)")
            
            results = recognize_multiple_songs_supabase(
                conn,
                temp_path,
                segment_duration=segment_duration,
                min_confidence=min_confidence,
                overlap=overlap,
                uncertain_out=uncertain
            )
            
        else:
            raise HTTPException(status_code=400, detail="Invalid mode. Use 'single' or 'multiple'")
        
        # Format the results for JSON output
        formatted_results = []
        if results:
            for res in results:
                # Handle both single and multiple song detection formats
                if "offset" in res:  # Single song detection format
                    formatted_results.append({
                        "song": res.get("song"),
                        "position": res.get("position"),  
                        "confidence": res.get("confidence")
                    })
                else:  # Multiple song detection format
                    # Format the position information
                    start_time = res.get("start_time", 0)
                    end_time = res.get("end_time", 0)
                    position_str = f"{format_time_position(start_time)} - {format_time_position(end_time)}"
                    
                    formatted_results.append({
                        "song": res.get("song"),
                        "position": position_str,
                        "confidence": res.get("confidence")
                    })
        
        return RecognitionResponse(results=formatted_results, uncertain=[{
            "song": song["song"],
            "position": f"{format_time_position(song['start_time'])} - {format_time_position(song['end_time'])}",
            "confidence": song["confidence"],
            "runner_up": song["runner_up"],
        } for song in uncertain])

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error during recognition: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Always clean up the temporary file
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        # Always close the database connection
        if conn:
            conn.close()

def save_upload(audio_file):
    """Copy an uploaded file to a uniquely named temporary file and return its path."""
    import shutil

    suffix = os.path.splitext(audio_file.filename or "")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        shutil.copyfileobj(audio_file.file, temp_file)
        return temp_file.name

# These two are plain functions (not async) so the API stays responsive while they run.
@app.post("/remove_dialog")
def remove_dialog(audio_file: UploadFile = File(..., description="Audio file with speech over music")):
    """Return the music of the audio as MP3, without dialogue and sound effects."""
    from fastapi.responses import FileResponse
    from starlette.background import BackgroundTask

    temp_path = save_upload(audio_file)
    try:
        music_path = lyric_detection.remove_dialog(temp_path)
    except lyric_detection.LyricDetectionUnavailable as e:
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        print(f"Error removing dialogue: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.remove(temp_path)
    return FileResponse(music_path, media_type="audio/mpeg", background=BackgroundTask(os.remove, music_path))

@app.post("/detect_music")
def detect_music(audio_file: UploadFile = File(..., description="Audio file to look for music in")):
    """The parts of the audio with music, whether or not the song is known: [{start, end, score}] in seconds."""
    temp_path = save_upload(audio_file)
    try:
        return {"threshold": music_detection.THRESHOLD, "segments": music_detection.detect_music(temp_path)}
    except music_detection.MusicDetectionUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.remove(temp_path)


@app.post("/recognize_lyrics")
def recognize_lyrics(
    audio_file: UploadFile = File(..., description="Audio file to recognize"),
    language: str = Form(default="id", description="Language of the songs: id, en or both (both takes twice as long)")
):
    """Recognize songs by comparing the sung words with the stored lyrics."""
    import time

    if language not in lyric_detection.LANGUAGES:
        raise HTTPException(status_code=400, detail="language must be id, en or both")

    conn = connect_to_db()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    try:
        songs = lyric_detection.load_songs(conn)
    finally:
        conn.close()

    started = time.time()
    temp_path = save_upload(audio_file)
    try:
        results, transcripts = lyric_detection.detect(temp_path, songs, language)
    except lyric_detection.LyricDetectionUnavailable as e:
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        print(f"Error during lyric recognition: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.remove(temp_path)

    for result in results:
        result["position"] = (
            f"{format_time_position(result['start_time'])} - {format_time_position(result['end_time'])}"
        )
    return {
        "results": results,
        "transcripts": transcripts,
        "songs_with_lyrics": len(songs),
        "seconds": round(time.time() - started, 1)
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint to verify the API is running"""
    try:
        conn = connect_to_db()
        if conn:
            conn.close()
            return HealthResponse(status="healthy", database="connected")
        else:
            return HealthResponse(status="unhealthy", database="disconnected")
    except Exception as e:
        return HealthResponse(status="unhealthy", error=str(e))

# Optional: Add a root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Song Recognition API",
        "version": "1.0.0",
        "endpoints": {
            "/recognize": "POST - Upload audio file for song recognition",
            "/recognize_lyrics": "POST - Recognize songs by their sung lyrics",
            "/remove_dialog": "POST - Return the music of an audio file without the dialogue (MP3)",
            "/detect_music": "POST - Find the parts of an audio file with music, known songs or not",
            "/add_song": "POST - Add a song (and optionally its lyrics) to the database",
            "/lyrics/search": "GET - Search reference lyrics by title and artist",
            "/health": "GET - Check API health status",
            "/docs": "GET - API documentation (Swagger UI)",
            "/redoc": "GET - API documentation (ReDoc)"
        }
    }

@app.get("/lyrics/search")
def lyrics_search(title: str, artist: str = "", duration: Optional[float] = None):
    """Search reference lyrics on LRCLIB. Best match first."""
    import requests

    if not title.strip():
        raise HTTPException(status_code=400, detail="title is required")
    try:
        return {"results": search_lyrics(title.strip(), artist.strip(), duration)}
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Lyrics service unavailable: {e}")

@app.post("/add_song")
async def add_song(
    audio_file: UploadFile = File(..., description="Audio file to add to database"),
    song_title: str = Form(..., description="Title of the song"),
    artist: str = Form(default="", description="Artist (singer) name (optional)"),
    composer: str = Form(default="", description="Composer name(s) (optional)"),
    lyrics: str = Form(default="", description="Reference lyrics (optional)"),
    synced_lyrics: str = Form(default="", description="Lyrics with timestamps in LRC format (optional)"),
    language: str = Form(default="", description="Lyrics language, e.g. id / en / ja; guessed when empty"),
    instrumental: bool = Form(default=False, description="True when the song has no vocals"),
    lyrics_source: str = Form(default="", description="Where the lyrics came from"),
    allow_duplicate: bool = Form(default=False, description="Add even if the same title and artist exist")
):
    """
    Add a new song to the database by generating and storing its fingerprints.
    Lyrics, when given, are stored in the same transaction.
    """
    import uuid
    from datetime import date
    from SearchMultipleSongCloud import fingerprint_song
    
    # Validate file
    if not audio_file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    # Establish database connection
    conn = connect_to_db()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    
    temp_path = None
    try:
        if not allow_duplicate:
            duplicate = find_duplicate_song(conn, song_title, artist)
            if duplicate:
                raise HTTPException(status_code=409, detail=f"Song already exists: '{duplicate[1]}'")

        # Save uploaded file temporarily
        suffix = os.path.splitext(audio_file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            content = await audio_file.read()
            temp_file.write(content)
        
        # Generate fingerprints
        print(f"Generating fingerprints for: {song_title}")
        fingerprints = fingerprint_song(temp_path)
        
        if not fingerprints:
            raise HTTPException(status_code=400, detail="Could not generate fingerprints from audio file")
        
        # Generate unique song ID
        song_id = str(uuid.uuid4())
        
        # Combine title and artist
        full_title = f"{artist} - {song_title}" if artist else song_title
        
        # Get current date
        current_date = date.today()
        
        # Insert song into database
        cursor = conn.cursor()
        
        # Insert song record WITH all required fields
        cursor.execute(
            """
            INSERT INTO cala_mdm_songs 
            (szsongid, szsongtitle, szcomposerid, szperformerid, bactive, szcreatedby, dtmcreated, dtmupdated)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                song_id,                    # szsongid
                full_title,                 # szsongtitle
                composer.strip(),           # szcomposerid
                artist,                     # szperformerid (the singer)
                True,                       # bactive (set to True/active)
                'system',                   # szcreatedby
                current_date,               # dtmcreated
                current_date                # dtmupdated
            )
        )
        
        # Insert fingerprints in batch
        fingerprint_data = [
            (str(fp_hash), song_id, float(timestamp))
            for fp_hash, timestamp in fingerprints
        ]
        
        from psycopg2.extras import execute_values
        execute_values(
            cursor,
            """
            INSERT INTO "CALA_MDM_FINGERPRINTS" ("intHash", "szSongID", "offSetTime")
            VALUES %s
            """,
            fingerprint_data
        )
        
        lyrics = lyrics.strip()
        has_lyrics = bool(lyrics) or instrumental
        if has_lyrics:
            insert_lyrics(
                cursor,
                song_id,
                "" if instrumental else lyrics,
                "" if instrumental else synced_lyrics.strip(),
                language or guess_language(lyrics),
                instrumental,
                lyrics_source
            )
        
        conn.commit()
        cursor.close()
        
        return {
            "success": True,
            "message": f"Successfully added '{full_title}' to database",
            "song_id": song_id,
            "fingerprints_count": len(fingerprints),
            "lyrics_saved": has_lyrics
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error adding song: {e}")
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        if conn:
            conn.close()

if __name__ == "__main__":
    import uvicorn
    # 127.0.0.1 keeps the API reachable only from this server. Run a single process:
    # every extra worker would load Whisper again and start its own fingerprint pool.
    uvicorn.run(app, host=os.getenv("API_HOST", "127.0.0.1"), port=int(os.getenv("API_PORT", "5000")))