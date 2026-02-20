import cv2
import numpy as np
import os

frames_dir = "frames"
out_dir = "traj_out"
os.makedirs(out_dir, exist_ok=True)

for img_name in sorted(os.listdir(frames_dir)):
    frame = cv2.imread(os.path.join(frames_dir,img_name))
    h,w,_ = frame.shape

    pts = []
    for i in range(10):
        pts.append((w//2, h - i*40))

    for p in pts:
        cv2.circle(frame,p,5,(255,0,0),-1)

    cv2.polylines(frame,[np.array(pts)],False,(255,0,0),3)

    cv2.imwrite(os.path.join(out_dir,img_name),frame)

print("Trajectory overlay done")
