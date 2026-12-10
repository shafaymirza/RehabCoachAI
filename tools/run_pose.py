"""Cache YOLO11-pose skeletons of a clip: run_pose.py out.npz clip.mp4 [model]"""
import sys,cv2,numpy as np
from ultralytics import YOLO
out,src=sys.argv[1:3]; m=YOLO(sys.argv[3] if len(sys.argv)>3 else 'yolo11m-pose.pt')
idx,kp,box=[],[],[]; c=cv2.VideoCapture(src); W,H,fps=c.get(3),c.get(4),c.get(5)
for r in m(src,stream=True,verbose=False,conf=.3):
    i=len(idx); idx.append(i)
    if len(r.boxes)==0: kp.append(np.full((17,3),np.nan)); box.append([np.nan]*4); continue
    x=r.boxes.xyxy.numpy(); j=((x[:,2]-x[:,0])*(x[:,3]-x[:,1])).argmax(); k=r.keypoints.data[j].numpy().copy(); k[:,:2]/=[W,H]; kp.append(k); box.append(x[j]/[W,H,W,H])
np.savez_compressed(out,idx=idx,kp=np.array(kp,np.float32),box=np.array(box,np.float32),W=W,H=H,fps=fps); print(src,len(idx))
