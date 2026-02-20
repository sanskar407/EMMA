from ultralytics import YOLO
import cv2
import os

model = YOLO("yolov8n.pt")

frames_dir = "frames"
out_dir = "det_out"
os.makedirs(out_dir, exist_ok=True)

for img_name in sorted(os.listdir(frames_dir)):
    path = os.path.join(frames_dir, img_name)
    frame = cv2.imread(path)

    results = model(frame)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        label = f"{model.names[cls]} {conf:.2f}"
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame,label,(x1,y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)

    cv2.imwrite(os.path.join(out_dir,img_name),frame)

print("Detection done")
