"""Classical video monitoring; no trained neural network required."""
import cv2
import numpy as np
import yaml
from pathlib import Path


def load_config(path='config.yaml'):
    return yaml.safe_load(Path(path).read_text())


def stabilize(previous, current, frame, mask):
    points = cv2.goodFeaturesToTrack(previous, 150, .01, 7, mask=mask)
    if points is None or len(points)<6: return frame, 0., False
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if nxt is None or status is None: return frame, 0., False
    good = status.ravel()==1
    if good.sum()<6: return frame, 0., False
    M, inliers = cv2.estimateAffinePartial2D(nxt[good], points[good], method=cv2.RANSAC, ransacReprojThreshold=2)
    if M is None or inliers is None or inliers.sum()<6: return frame, 0., False
    return cv2.warpAffine(frame,M,(frame.shape[1],frame.shape[0]),borderMode=cv2.BORDER_REPLICATE), float(np.linalg.norm(M[:,2])), True


class Monitor:
    def __init__(self, cfg, robust=True):
        self.cfg=cfg; self.robust=robust; self.bg=cv2.createBackgroundSubtractorMOG2(history=cfg['history'],varThreshold=cfg['variance_threshold'],detectShadows=False)
        self.reference=None; self.prev=None; self.ref_level=None; self.index=0; self.streak=0
        self.clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))

    def step(self, frame):
        c=self.cfg; w,h=c['width'],c['height']; frame=cv2.resize(frame,(w,h)); gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        x,y,r,b=c['roi']; roi=np.zeros((h,w),np.uint8); roi[y:b,x:r]=255
        background=cv2.bitwise_not(roi); background[:5]=0; background[-5:]=0; background[:,:5]=0; background[:,-5:]=0
        if self.reference is None: self.reference=gray.copy(); self.ref_level=float(np.median(gray[background>0]))
        shift=0.; aligned=False
        if self.robust:
            frame,shift,aligned=stabilize(self.reference,gray,frame,background)
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            level=float(np.median(gray[background>0])); gray=np.clip(gray.astype(np.float32)*self.ref_level/max(level,1),0,255).astype(np.uint8)
            gray=self.clahe.apply(gray)
        gray=cv2.GaussianBlur(gray,(5,5),0)
        warm=self.index<c['warmup']; fg=self.bg.apply(gray,learningRate=.12 if warm else c['learning_rate'])
        fg=cv2.bitwise_and(fg,roi); k=np.ones((3,3),np.uint8); fg=cv2.morphologyEx(fg,cv2.MORPH_OPEN,k); fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,k,iterations=2)
        n,labels,stats,_=cv2.connectedComponentsWithStats(fg); clean=np.zeros_like(fg)
        for i in range(1,n):
            if stats[i,cv2.CC_STAT_AREA]>=c['min_area']: clean[labels==i]=255
        occupancy=float(np.count_nonzero(clean)/(max(1,(r-x)*(b-y))))
        motion=0.
        if self.prev is not None:
            flow=cv2.calcOpticalFlowFarneback(self.prev,gray,None,.5,2,15,2,5,1.2,0)
            region=clean>0
            if region.any(): motion=float(np.mean(np.linalg.norm(flow[region],axis=1)))
        self.prev=gray; self.index+=1
        # Independent cues: unusually large foreground occupancy or moving foreground.
        score=max(occupancy/c['occupancy_threshold'], (motion/c['motion_threshold'])*min(1.,occupancy/c['motion_min_occupancy']))
        self.streak=self.streak+1 if score>=1 and not warm else 0
        alarm=self.streak>=c['persistence']; overlay=frame.copy(); cv2.rectangle(overlay,(x,y),(r,b),(0,255,255),1)
        contours,_=cv2.findContours(clean,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            a,d,e,f=cv2.boundingRect(contour); cv2.rectangle(overlay,(a,d),(a+e,d+f),(0,0,255) if alarm else (0,255,0),1)
        cv2.putText(overlay,f'{"ALARM" if alarm else "NORMAL"} score={score:.2f}',(8,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255) if alarm else (0,255,0),1,cv2.LINE_AA)
        return {'alarm':bool(alarm),'score':float(score),'occupancy':occupancy,'motion':motion,'shift':shift,'alignment_ok':aligned,'warmup':warm},clean,overlay
