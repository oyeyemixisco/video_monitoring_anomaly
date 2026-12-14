import cv2,numpy as np
from monitor import Monitor,load_config,stabilize
from demo import generate


def test_generator():
    seq=list(generate()); assert len(seq)==240; assert sum(e!='normal' for _,_,e in seq)==40; assert seq[120][1].shape==(200,320)

def test_alignment_no_features():
    gray=np.zeros((40,40),np.uint8); frame=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR); out,shift,ok=stabilize(gray,gray,frame,np.full_like(gray,255)); assert not ok and shift==0 and np.array_equal(out,frame)

def test_alignment_translation():
    rng=np.random.default_rng(42); gray=rng.integers(0,255,(100,100),dtype=np.uint8); moved=cv2.warpAffine(gray,np.float32([[1,0,3],[0,1,-2]]),(100,100)); _,shift,ok=stabilize(gray,moved,cv2.cvtColor(moved,cv2.COLOR_GRAY2BGR),np.full_like(gray,255)); assert ok and abs(shift-np.sqrt(13))<1

def test_monitor_warmup_and_roi():
    c=load_config(); model=Monitor(c); frame,_,_=next(generate()); result,mask,overlay=model.step(frame); assert result['warmup'] and not result['alarm']; assert mask.shape==(200,320) and overlay.shape==(200,320,3); assert not mask[:72].any()

def test_obstruction_detection():
    cv2.setNumThreads(1); model=Monitor(load_config()); results=[model.step(frame)[0]['alarm'] for frame,_,_ in generate()]; assert sum(results[110:150])>=30; assert not any(results[:30])
