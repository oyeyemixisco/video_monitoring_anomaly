import argparse,json,time
from pathlib import Path
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support,confusion_matrix
from monitor import Monitor,load_config
from demo import generate


def evaluate(out='results/demo',config='config.yaml',seed=42):
    cv2.setNumThreads(1); c=load_config(config); out=Path(out); out.mkdir(parents=True,exist_ok=True); metrics={}; traces={}; examples={}
    for name,robust in [('baseline',False),('robust',True)]:
        model=Monitor(c,robust); truth=[]; pred=[]; scores=[]; ious=[]; elapsed=0.; cases={}; writer=None
        if robust: writer=cv2.VideoWriter(str(out/'annotated_demo.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(c['width'],c['height']))
        for i,(frame,gt,event) in enumerate(generate(seed)):
            start=time.perf_counter(); result,mask,overlay=model.step(frame); elapsed+=time.perf_counter()-start
            if writer is not None: writer.write(overlay)
            scores.append(result['score'])
            if i in (80,125,180): cases[i]=(frame.copy(),mask.copy(),overlay.copy())
            if result['warmup']: continue
            truth.append(event!='normal'); pred.append(result['alarm'])
            # Ground truth is in reference coordinates; jitter interval excluded from pixel IoU.
            if not 165<=i<205:
                x,y,r,b=c['roi']; a=gt[y:b,x:r]>0; z=mask[y:b,x:r]>0; union=(a|z).sum(); ious.append(float((a&z).sum()/union) if union else 1.)
        if writer is not None: writer.release()
        p,r,f,_=precision_recall_fscore_support(truth,pred,average='binary',zero_division=0); tn,fp,fn,tp=confusion_matrix(truth,pred,labels=[False,True]).ravel()
        metrics[name]={'precision':float(p),'recall':float(r),'f1':float(f),'false_alarm_rate':float(fp/(fp+tn)),'mean_foreground_iou_non_jitter':float(np.mean(ious)),'fps_processing_only':240/elapsed,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}; traces[name]=scores; examples[name]=cases
    result={'dataset':'controlled synthetic traffic-like video','seed':seed,'frames':240,'evaluated_frames':210,'positive_frames':40,'metrics':metrics}; (out/'metrics.json').write_text(json.dumps(result,indent=2))
    fig,ax=plt.subplots(figsize=(10,3.8));
    for name,values in traces.items(): ax.plot(values,label=name,alpha=.85)
    ax.axhline(1,ls='--',color='gray'); ax.axvspan(110,149,alpha=.15,color='red',label='obstruction'); ax.axvspan(65,99,alpha=.12,color='orange',label='dimming'); ax.axvspan(165,204,alpha=.12,color='blue',label='camera jitter'); ax.set(xlabel='Frame',ylabel='Alarm score',title='Controlled video monitoring'); ax.legend(ncol=3,fontsize=8); fig.tight_layout(); fig.savefig(out/'alarm_trace.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(10,6));
    for row,i in enumerate((80,125,180)):
        frame,_,overlay=examples['robust'][i]; axes[row,0].imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)); axes[row,1].imshow(examples['baseline'][i][1],cmap='gray',vmin=0,vmax=255); axes[row,2].imshow(cv2.cvtColor(overlay,cv2.COLOR_BGR2RGB));
        for col,title in enumerate(('Input','Baseline mask','Robust overlay')): axes[row,col].set_title(f'{title} – frame {i}'); axes[row,col].axis('off')
    fig.tight_layout(); fig.savefig(out/'examples.png',dpi=150); plt.close(fig); print(json.dumps(result,indent=2)); return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='results/demo'); p.add_argument('--config',default='config.yaml'); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); evaluate(a.out,a.config,a.seed)
