import cv2
import os

video_path = "input.mp4"
output_dir = "frames"
os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    cv2.imwrite(f"{output_dir}/{frame_id:06d}.jpg", frame)
    frame_id += 1

cap.release()
print("Frames extracted:", frame_id)
