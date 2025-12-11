# pip install opencv-python

import cv2
import numpy as np
import subprocess

# CONFIG
input_video = "uspsa.mp4"
output_video = "output_with_frames.mp4"
temp_video = "temp_no_audio.mp4"
timestamps_file = "timestamps.txt"  # one float number per line (seconds)

# Load timestamps
with open(timestamps_file, "r") as f:
    timestamps = sorted([float(x.strip()) for x in f if x.strip()])

# Open input video
cap = cv2.VideoCapture(input_video)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Calculate target frames to mark
frames_to_mark = [int(ts * fps) for ts in timestamps]

# Write temporary video WITHOUT audio
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))

frame_index = 0
mark_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Draw border + timestamp text if this frame is a marked frame
    if frame_index in frames_to_mark:
        # Border color
        thickness = 50
        color = (0, 255, 0) if mark_idx == 0 else (0, 0, 255)
        cv2.rectangle(frame, (0, 0), (width - 1, height - 1), color, thickness)

        # Draw timestamp text (white)
        ts = timestamps[mark_idx]
        text = f"{ts:.2f}s"
        cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA)

        mark_idx += 1

    # Draw shift time for frames between timestamps
    # Find the interval this frame is in
    for i in range(len(timestamps) - 1):
        start_frame = int(timestamps[i] * fps)
        end_frame = int(timestamps[i + 1] * fps)
        if start_frame <= frame_index < end_frame:
            # Time difference between the two timestamps
            shift_time = timestamps[i + 1] - timestamps[i]
            text = f"Shift: {shift_time:.2f}s"
            cv2.putText(frame, text, (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 3, cv2.LINE_AA)
            break

    out.write(frame)
    frame_index += 1

cap.release()
out.release()

print("Video processing done. Merging audio...")

# --- MERGE AUDIO BACK USING FFMPEG ---
cmd = [
    "ffmpeg", "-y",
    "-i", temp_video,
    "-i", input_video,
    "-map", "0:v",
    "-map", "1:a?",
    "-c:v", "copy",
    "-c:a", "copy",
    output_video
]

subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

print("Done! Output saved as", output_video)
