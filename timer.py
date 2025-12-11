# conda create -n py311 python=3.11
# conda activate py311
# pip install pydub librosa soundfile numpy scipy
# pip install matplotlib
# conda install -c conda-forge ffmpeg

# ffmpeg -i uspsa.mp4 -ac 1 -ar 44100 uspsa.wav
# python timer.py

import librosa
import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

# ----------------------------
# CONFIG
# ----------------------------
AUDIO_FILE = "uspsa.wav"
NUM_SHOTS = 13          # total peaks to detect (including the first beep)
MIN_SHOT_INTERVAL = 0.15  # minimum separation between peaks in seconds

# ----------------------------
# LOAD AUDIO
# ----------------------------
y, sr = librosa.load(AUDIO_FILE, sr=None)

# RMS energy
frame_len = int(0.01 * sr)  # 10 ms window
rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=frame_len)[0]
times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=frame_len)

# ----------------------------
# DETECT ALL PEAKS
# ----------------------------
peaks, _ = find_peaks(rms, distance=int(MIN_SHOT_INTERVAL * sr / frame_len))

# ----------------------------
# SELECT TOP N PEAKS
# ----------------------------
# Keep the top NUM_SHOTS peaks by amplitude
peak_values = rms[peaks]
top_indices = np.argsort(peak_values)[-NUM_SHOTS:]  # indices of top peaks
top_peaks = peaks[top_indices]

# Sort by time
all_peaks = np.sort(top_peaks)
shot_times = times[all_peaks]

# ----------------------------
# CALCULATE DELTA TIMES
# ----------------------------
delta_times = np.diff(shot_times, prepend=shot_times[0])  # first delta = 0

# ----------------------------
# PRINT RESULTS
# ----------------------------
print("Detected Shots:")
for i, t in enumerate(shot_times):
    # print(f"{t:.3f} sec  (Δ={delta_times[i]:.3f} sec)")
    print(f"{t:.6f}")

# ----------------------------
# VISUALIZE
# ----------------------------
plt.figure(figsize=(12,4))
plt.plot(times, rms, label="RMS Energy")
plt.scatter(times[all_peaks], rms[all_peaks], color='red', label='Detected Shots')

# Annotate each shot with delta time
for i, peak in enumerate(all_peaks):
    if i ==0:
        plt.text(times[peak], rms[peak]+0.005, f"Timer Sart", 
                 ha='center', color='green', fontsize=9)
    else:
        plt.text(times[peak], rms[peak]+0.005, f"{delta_times[i]:.2f}s", 
                 ha='center', color='blue', fontsize=9)

plt.title("Gunshot Detection with Shift Time (Time from last shoot to current shoot)")
plt.xlabel("Time (sec)")
plt.ylabel("RMS Energy")
plt.legend()
plt.show()
