import os
import glob
import pickle
import numpy as np
import librosa
import streamlit as st
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter

# ==========================================
# CONSTANTS & CONFIGURATION
# ==========================================
TARGET_SR = 11025          # Downsample to save memory/speed up calculations
NEIGHBORHOOD_SIZE = 15     # Peak detection sliding window dimension
THRESHOLD_DB = -45          # Drop background structural noise peaks
MAX_TIME_GAP = 3.0          # Maximum horizontal target zone boundary (seconds)
MIN_TIME_GAP = 0.1          # Minimum horizontal target zone boundary (seconds)
MAX_FREQ_GAP = 500          # Maximum vertical frequency target zone boundary (Hz)
DB_FILE = "song_database.pkl"

# ==========================================
# CORE ALGORITHM ENGINE
# ==========================================

def get_constellation_peaks(audio_data, fs):
    """Computes spectrogram and extracts high-intensity localized peak landmarks."""
    # Compute Short-Time Fourier Transform (STFT)
    stft_matrix = librosa.stft(audio_data, n_fft=2048, hop_length=1024)
    Sxx = np.abs(stft_matrix)
    
    # Scale to logarithmic Decibel values
    Sxx_db = 10 * np.log10(Sxx + 1e-12)
    
    # 2D Sliding window filter to extract local maxima
    local_max = (maximum_filter(Sxx_db, size=NEIGHBORHOOD_SIZE) == Sxx_db)
    is_loud = (Sxx_db > THRESHOLD_DB)
    peaks_mask = local_max & is_loud
    
    # Vectorized mapping to absolute frequency/time values
    frequencies = librosa.fft_frequencies(sr=fs, n_fft=2048)
    times = librosa.frames_to_time(np.arange(Sxx.shape[1]), sr=fs, hop_length=1024)
    
    freq_indices, time_indices = np.where(peaks_mask)
    peaks = [[frequencies[f], times[t]] for f, t in zip(freq_indices, time_indices)]
    return peaks, frequencies, times, Sxx_db


def generate_hashes(peaks):
    """Combines peaks within a bounded 2D target zone into geometric structural keys."""
    hashes = []
    sorted_peaks = sorted(peaks, key=lambda x: x[1]) # Sort by time
    num_peaks = len(sorted_peaks)
    
    for i in range(num_peaks):
        freq_anchor, time_anchor = sorted_peaks[i]
        
        for j in range(i + 1, num_peaks):
            freq_target, time_target = sorted_peaks[j]
            delta_t = time_target - time_anchor
            
            if delta_t > MAX_TIME_GAP:
                break # Past target box right-edge boundary
            if delta_t < MIN_TIME_GAP:
                continue # Inside dead zone buffer
            if abs(freq_target - freq_anchor) > MAX_FREQ_GAP:
                continue # Outside vertical frequency limits
                
            # Pack signature key: (f_anchor, f_target, delta_t)
            hash_key = (int(freq_anchor), int(freq_target), round(delta_t, 3))
            hashes.append((hash_key, time_anchor))
            
    return hashes

# ==========================================
# DATABASE INDEXING SUBSYSTEM
# ==========================================

def build_database():
    """Scans neighboring directory for audio tracks, hashes them, and caches data & audio."""
    # Layout: {'hashes': {hash_key: [(song_name, t_db_anchor), ...]}, 'audio': {song_name: (y, fs)}}
    database = {'hashes': {}, 'audio': {}} 
    mp3_files = glob.glob("*.mp3")
    
    if not mp3_files:
        return None

    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, file_path in enumerate(mp3_files):
        song_name = os.path.basename(file_path)
        status_text.text(f"Indexing track ({idx+1}/{len(mp3_files)}): {song_name}...")
        
        try:
            # Load and downsample raw file
            y, fs = librosa.load(file_path, sr=TARGET_SR, mono=True)
            peaks, _, _, _ = get_constellation_peaks(y, fs)
            song_hashes = generate_hashes(peaks)
            
            # Cache the raw audio arrays for side-by-side visualization lookups
            database['audio'][song_name] = (y, fs)
            
            # Map tracking keys into internal dictionary reference
            for hash_key, t_anchor in song_hashes:
                if hash_key not in database['hashes']:
                    database['hashes'][hash_key] = []
                database['hashes'][hash_key].append((song_name, t_anchor))
                
        except Exception as e:
            st.error(f"Failed to process {song_name}: {e}")
            
        progress_bar.progress((idx + 1) / len(mp3_files))
        
    status_text.text("Saving indexed hash footprints and audio signals to disk...")
    with open(DB_FILE, "wb") as f:
        pickle.dump(database, f)
        
    progress_bar.empty()
    status_text.empty()
    return database


def load_database():
    """Loads database index or initiates initial setup compile if file is absent."""
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "rb") as f:
            return pickle.load(f)
    else:
        st.info("No compiled song database cache file found. Commencing initialization script...")
        db = build_database()
        if db is None:
            st.error("Initialization halted: Put at least one `.mp3` file next to this script.")
            st.stop()
        st.success("Successfully compiled and preserved track index cache!")
        return db

# ==========================================
# STREAMLIT INTERFACE AND MATCHING PIPELINE
# ==========================================

st.title("🎵 Sonica: Audio Fingerprint Identifier")
st.write("An industrial-grade acoustic fingerprint matching application with visual spectrogram comparison pipelines.")

# Load signature cache mapping automatically
database = load_database()

with st.sidebar:
    st.header("Database Administration")
    st.write(f"Currently tracking **{len(database['hashes'])}** distinct acoustic hash features.")
    st.write(f"Indexed Songs: **{len(database['audio'])}** tracks")
    if st.button("Re-scan & Rebuild Database"):
        if os.path.exists(DB_FILE):
            os.remove(DB_FILE)
        st.rerun()

# Audio Query Interface upload mechanism
uploaded_clip = st.file_uploader("Upload an unknown audio query clip segment (.mp3, .wav)", type=["mp3", "wav"])

if uploaded_clip is not None:
    st.info("Analyzing query clip features...")
    
    # 1. Parse uploaded binary stream object directly via Librosa
    y_query, fs_query = librosa.load(uploaded_clip, sr=TARGET_SR, mono=True)
    query_duration = len(y_query) / fs_query
    
    # 2. Extract relative signatures
    peaks_q, freqs_q, times_q, Sxx_db_q = get_constellation_peaks(y_query, fs_query)
    query_hashes = generate_hashes(peaks_q)
    
    st.write(f"Extracted **{len(peaks_q)}** peaks producing **{len(query_hashes)}** validation hash tokens.")
    
    if not query_hashes:
        st.warning("Could not extract distinctive structural features. Increase clip length or use an input with less noise.")
    else:
        # 3. Process matches tracking time differences
        matches = {} # Structure: { song_name: [offset1, offset2, ...] }
        hash_indices = database['hashes']
        
        for hash_key, t_query_anchor in query_hashes:
            if hash_key in hash_indices:
                for song_name, t_db_anchor in hash_indices[hash_key]:
                    # Core mathematical alignment equation
                    offset = t_db_anchor - t_query_anchor
                    
                    if song_name not in matches:
                        matches[song_name] = []
                    matches[song_name].append(offset)
                    
        # 4. Search through offset maps to find the highest histogram spike
        winning_song = None
        max_votes = 0
        winning_offsets = []
        
        for song_name, offsets in matches.items():
            # Bin offsets into narrow buckets to isolate structural alignment groupings
            counts, bin_edges = np.histogram(offsets, bins=np.arange(min(offsets), max(offsets) + 0.1, 0.05))
            highest_spike = np.max(counts) if len(counts) > 0 else 0
            
            if highest_spike > max_votes:
                max_votes = highest_spike
                winning_song = song_name
                winning_offsets = offsets
                
        # 5. Output Verification Results
        st.subheader("Match Verdict:")
        
        if max_votes > 5: 
            st.balloons()
            st.success(f"**MATCH IDENTIFIED:** `{winning_song}`")
            st.metric(label="System Identification Confidence Score (Matched Aligned Nodes)", value=f"{max_votes} hits")
            
            # Calculate where the clip started in the database track using the histogram peak offset
            counts, bin_edges = np.histogram(winning_offsets, bins=np.arange(min(winning_offsets), max(winning_offsets) + 0.1, 0.05))
            best_bin_idx = np.argmax(counts)
            estimated_offset_time = bin_edges[best_bin_idx]
            
            st.write(f"Estimated alignment position: Track clip begins at **{estimated_offset_time:.2f} seconds** into the original song file.")
            
            # --- SPECTROGRAM COMPARISON PIPELINE ---
            st.subheader("📊 Spectrogram Structural Comparison")
            
            # Fetch matching original track data from our cache
            y_db, fs_db = database['audio'][winning_song]
            
            # Slice matching window segment from original song track
            start_sample = int(max(0, estimated_offset_time * fs_db))
            end_sample = int(min(len(y_db), (estimated_offset_time + query_duration) * fs_db))
            y_db_sliced = y_db[start_sample:end_sample]
            
            # Recompute the corresponding database window spectrogram segment
            _, _, _, Sxx_db_db_track = get_constellation_peaks(y_db_sliced, fs_db)
            
            # Generate Side-by-Side Spectrogram comparison figure
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
            
            # Plot Current Audio Query Clip Spectrogram
            im1 = ax1.pcolormesh(times_q, freqs_q, Sxx_db_q, shading='gouraud', cmap='magma')
            ax1.set_title("Current Uploaded Query Audio")
            ax1.set_ylabel("Frequency [Hz]")
            ax1.set_xlabel("Time [sec]")
            ax1.set_ylim(0, 4000)
            fig.colorbar(im1, ax=ax1, label="Intensity [dB]")
            
            # Plot Matched Reference Song Spectrogram Segment
            db_segment_times = np.linspace(0, len(y_db_sliced)/fs_db, Sxx_db_db_track.shape[1])
            db_segment_freqs = librosa.fft_frequencies(sr=fs_db, n_fft=2048)
            
            im2 = ax2.pcolormesh(db_segment_times, db_segment_freqs, Sxx_db_db_track, shading='gouraud', cmap='magma')
            ax2.set_title(f"Matched Database Reference Track\n({winning_song} Segment)")
            ax2.set_ylabel("Frequency [Hz]")
            ax2.set_xlabel("Relative Time [sec]")
            ax2.set_ylim(0, 4000)
            fig.colorbar(im2, ax=ax2, label="Intensity [dB]")
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # 7. Plot delta histogram verification graph underneath
            st.subheader("Statistical Verification Alignment Profile")
            fig_hist, ax_hist = plt.subplots(figsize=(10, 3.5))
            ax_hist.hist(winning_offsets, bins=100, color='#1DB954', edgecolor='black', alpha=0.85)
            ax_hist.set_xlabel("Relative Alignment Delta Offset Axis (Database Time minus Query Time)")
            ax_hist.set_ylabel("Congruent Node Match Frequency Counts")
            ax_hist.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig_hist)
            
        else:
            st.error("**UNKNOWN TRACK:** No reliable matching fingerprint profiles identified in database.")