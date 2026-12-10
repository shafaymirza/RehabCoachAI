"""YOLO11-pose skeletons for every image in the Squat Dataset zip -> data/kpts/squat.npz"""
import sys,zipfile,cv2,numpy as np
from ultralytics import YOLO
z=zipfile.ZipFile('data/raw/squat/d.zip'); m=YOLO('yolo11m-pose.pt'); K=[];Y=[];S=[];N=[]
names=[n for n in z.namelist() if n.lower().endswith('.jpg')]
for a in range(0,len(names),16):
    ims=[cv2.resize(cv2.imdecode(np.frombuffer(z.read(n),np.uint8),1),(640,640)) for n in names[a:a+16]]
    for n,r in zip(names[a:a+16],m.predict(ims,verbose=False,imgsz=480)):
        if not len(r.boxes): continue
        x=r.boxes.xyxy.numpy(); j=((x[:,2]-x[:,0])*(x[:,3]-x[:,1])).argmax(); K.append(r.keypoints.data[j].numpy().copy()); S.append(n.split('/')[0]); Y.append(n.split('/')[1].lower()); N.append(n)
    if a%800==0: print(a,flush=True)
np.savez_compressed('data/kpts/squat.npz',k=np.array(K,np.float32),y=Y,s=S,n=N); print('done',len(K))
