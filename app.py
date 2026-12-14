import tempfile
from pathlib import Path
import streamlit as st
import pandas as pd
from video import run
from evaluate import evaluate

st.title('Robust Video Monitoring')
st.caption('Classical computer vision research prototype • not a safety-certified system')
mode=st.radio('Source',['Controlled benchmark','Upload a video'])
if mode=='Controlled benchmark':
    if st.button('Run benchmark'):
        with st.spinner('Processing 480 frames...'):
            evaluate()
    root=Path('results/demo')
    if (root/'metrics.json').exists():
        st.json((root/'metrics.json').read_text()); st.image(str(root/'alarm_trace.png')); st.image(str(root/'examples.png'))
else:
    upload=st.file_uploader('Video',type=['mp4','avi','mov']); robust=st.checkbox('Illumination normalisation and camera alignment',True)
    if upload and st.button('Process video'):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/('input'+Path(upload.name).suffix); p.write_bytes(upload.getvalue()); out=Path(d)/'output'
            with st.spinner('Processing video...'): report=run(p,out,robust=robust)
            st.json(report); st.line_chart(pd.read_csv(out/'frames.csv').set_index('frame')[['score','occupancy']]); st.download_button('Download annotated video',(out/'annotated.mp4').read_bytes(),'annotated.mp4','video/mp4'); st.download_button('Download frame metrics',(out/'frames.csv').read_bytes(),'frames.csv','text/csv')
