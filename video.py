"""Run the monitor on a local video or an extracted CDnet scene."""
import argparse,csv,json,time
from pathlib import Path
import cv2,numpy as np
from monitor import Monitor,load_config


def run(source, out, config='config.yaml', robust=True):
    c=load_config(config); model=Monitor(c,robust); source=Path(source); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    cap=None; scene=source.is_dir(); files=sorted((source/'input').glob('*.jpg')) if scene else []
    if scene and not files: raise ValueError('Expected CDnet scene/input/*.jpg')
    if not scene:
        cap=cv2.VideoCapture(str(source))
        if not cap.isOpened(): raise ValueError(f'Cannot open {source}')
    fps=25 if scene else (cap.get(cv2.CAP_PROP_FPS) or 25)
    writer=cv2.VideoWriter(str(out/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(c['width'],c['height']))
    if not writer.isOpened(): raise RuntimeError('Cannot open video writer')
    rows=[]; tp=fp=fn=0; annotated_frames=0; elapsed=0
    temporal=(source/'temporalROI.txt') if scene else None
    lo,hi=map(int,temporal.read_text().split()) if temporal and temporal.exists() else (1,10**9)
    roi_file=source/'ROI.bmp'; valid_roi=cv2.imread(str(roi_file),0) if scene and roi_file.exists() else None
    if valid_roi is not None: valid_roi=cv2.resize(valid_roi,(c['width'],c['height']),interpolation=cv2.INTER_NEAREST)>0
    x,y,r,b=c['roi']; configured=np.zeros((c['height'],c['width']),bool); configured[y:b,x:r]=True
    try:
        i=0
        while True:
            if scene:
                if i>=len(files): break
                frame=cv2.imread(str(files[i])); name=files[i].stem.replace('in','gt',1); number=int(files[i].stem[2:])
            else:
                ok,frame=cap.read()
                if not ok: break
            if frame is None: raise ValueError('Unreadable frame')
            start=time.perf_counter(); result,mask,overlay=model.step(frame); elapsed+=time.perf_counter()-start; writer.write(overlay)
            rows.append({'frame':i,**result}); i+=1
            if scene and lo<=number<=hi and not result['warmup']:
                gt=cv2.imread(str(source/'groundtruth'/f'{name}.png'),0)
                if gt is not None:
                    gt=cv2.resize(gt,(c['width'],c['height']),interpolation=cv2.INTER_NEAREST)
                    valid=((gt==0)|(gt==255))&configured
                    if valid_roi is not None: valid &= valid_roi
                    if not valid.any(): continue
                    # Compensated mask uses reference coordinates, so don't report pixel scores on moving-camera scenes without alignment of labels.
                    a=gt==255; p=mask>0; tp+=int((a&p&valid).sum()); fp+=int((~a&p&valid).sum()); fn+=int((a&~p&valid).sum()); annotated_frames+=1
    finally:
        writer.release()
        if cap is not None: cap.release()
    if not rows: raise ValueError('No video frames')
    with (out/'frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    report={'source':str(source),'frames':len(rows),'alarm_frames':sum(r['alarm'] for r in rows),'fps_processing_only':len(rows)/elapsed,'foreground_annotated_frames':annotated_frames}
    if annotated_frames: report.update({'foreground_iou':tp/max(1,tp+fp+fn),'foreground_f1':2*tp/max(1,2*tp+fp+fn),'warning':'Use only fixed-camera scenes for pixel scores; not anomaly ground truth.'})
    (out/'metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--out',default='results/video'); p.add_argument('--config',default='config.yaml'); p.add_argument('--baseline',action='store_true'); a=p.parse_args(); run(a.source,a.out,a.config,not a.baseline)
