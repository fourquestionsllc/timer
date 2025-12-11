import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt

# ----------------------------
# 1. Load WAV
# ----------------------------
input_file = "uspsa.wav"
y, sr = librosa.load(input_file, sr=None)

# ----------------------------
# 2. Optional band-pass filter (500-3000 Hz)
# ----------------------------
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

b, a = butter_bandpass(500, 3000, sr, order=4)
y_filt = filtfilt(b, a, y)

# ----------------------------
# 3. Short-Time Energy for gunshot detection
# ----------------------------
frame_length = int(0.02 * sr)   # 20 ms frames
hop_length = int(0.01 * sr)     # 10 ms step

frames = librosa.util.frame(y_filt, frame_length=frame_length, hop_length=hop_length)
energy = np.sum(frames**2, axis=0)

# Threshold: mean + 2×std works well for gunshots
threshold = np.mean(energy) + 2*np.std(energy)

gunshot_mask = energy > threshold

# ----------------------------
# 4. Expand mask back to sample level
# ----------------------------
mask_signal = np.zeros_like(y_filt)

for i, hit in enumerate(gunshot_mask):
    start = i * hop_length
    end = start + frame_length
    if hit:
        mask_signal[start:end] = 1.0   # keep gunshot
    else:
        mask_signal[start:end] = 0.0   # mute background

# Smooth transitions (avoid harsh clicks)
mask_signal = filtfilt([1/10]*10, [1], mask_signal)

# ----------------------------
# 5. Apply mask — same length preserved
# ----------------------------
output = y_filt * mask_signal

# ----------------------------
# 6. Save result
# ----------------------------
output_file = "gunshots_only.wav"
sf.write(output_file, output, sr)

print("Done! Saved:", output_file)
