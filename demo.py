"""Deterministic synthetic traffic-like scenes with exact foreground masks."""
import cv2
import numpy as np


def generate(seed=42, frames=240):
    rng=np.random.default_rng(seed); h,w=200,320
    base=np.full((h,w,3),85,np.uint8); base[:65]=[105,140,130]; base[185:]=[105,140,130]
    for i in range(300):
        x=int(rng.integers(3,w-3)); y=int(rng.choice(np.r_[5:60,187:197])); cv2.circle(base,(x,y),int(rng.integers(1,4)),tuple(int(v) for v in rng.integers(40,200,3)),-1)
    for x in range(0,w,40): cv2.line(base,(x,125),(x+18,125),(170,170,170),2)
    for t in range(frames):
        frame=base.copy(); mask=np.zeros((h,w),np.uint8); event='normal'
        if t>=30:
            for i,y in enumerate([86,142]):
                x=(t*(2+i)+i*100)%380-40
                cv2.rectangle(frame,(x,y),(x+35,y+18),(40,120+30*i,225),-1); cv2.rectangle(mask,(x,y),(x+35,y+18),255,-1)
        if 110<=t<150:
            event='obstruction'; cv2.rectangle(frame,(65,80),(245,172),(30,90,245),-1); cv2.rectangle(mask,(65,80),(245,172),255,-1)
        if 65<=t<100: frame=np.clip(frame.astype(float)*.58,0,255).astype(np.uint8)
        if 165<=t<205:
            dx=int(5*np.sin(t*.5)); dy=int(4*np.cos(t*.4)); M=np.float32([[1,0,dx],[0,1,dy]])
            frame=cv2.warpAffine(frame,M,(w,h),borderMode=cv2.BORDER_REPLICATE)
        yield frame,mask,event
