
import cv2
from pathlib import Path

frames = sorted(Path("data/highway/input").glob("*.jpg"))

if not frames:
    raise RuntimeError("No highway images found.")

first_frame = cv2.imread(str(frames[0]))
height, width = first_frame.shape[:2]

output = Path("data/highway.mp4")

writer = cv2.VideoWriter(
    str(output),
    cv2.VideoWriter_fourcc(*"mp4v"),
    25,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create video.")

for frame_path in frames:
    frame = cv2.imread(str(frame_path))
    if frame is not None:
        writer.write(frame)

writer.release()

print(f"Video saved to: {output}")
print(f"Source frames: {len(frames)}")
