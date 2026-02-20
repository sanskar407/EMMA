import cv2
import os
from deep_sort_realtime.deepsort_tracker import DeepSort

tracker = DeepSort(max_age=30)

frames_dir = "frames"
out_dir = "track_out"
os.makedirs(out_dir, exist_ok=True)

tracks_history = {}

for img_name in sorted(os.listdir(frames_dir)):
    path = os.path.join(frames_dir, img_name)
    frame = cv2.imread(path)

    h,w,_ = frame.shape

    # dummy detection example
    # replace later with YOLO detections
    detections = []

    results = tracker.update_tracks(detections, frame=frame)

    for track in results:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l,t,r,b = map(int, track.to_ltrb())

        cx = (l+r)//2
        cy = (t+b)//2

        if track_id not in tracks_history:
            tracks_history[track_id] = []

        tracks_history[track_id].append((cx,cy))

        # draw trajectory
        for p in tracks_history[track_id]:
            cv2.circle(frame,p,2,(255,0,0),-1)

        cv2.rectangle(frame,(l,t),(r,b),(0,255,0),2)
        cv2.putText(frame,f"ID {track_id}",(l,t-5),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)

    cv2.imwrite(os.path.join(out_dir,img_name),frame)

print("Tracking done")
