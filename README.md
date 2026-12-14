# Robust Video Monitoring and Multicriteria Anomaly Detection

A CPU-based computer vision prototype for monitoring traffic scenes, detecting unusual foreground occupancy and motion, and investigating robustness to illumination changes and camera jitter.

### Dashboard

<img width="1792" height="1120" alt="Screenshot 2026-12-14 at 12 40 43" src="https://github.com/user-attachments/assets/0fe1f1a1-cf90-4c31-8fed-cf86b3b32909" />

<img width="1792" height="1120" alt="Screenshot 2026-12-14 at 12 41 26" src="https://github.com/user-attachments/assets/35dac41a-7196-42ff-9066-9a15195e9596" />

<img width="1792" height="1120" alt="Screenshot 2026-12-14 at 12 43 40" src="https://github.com/user-attachments/assets/cca00601-3b51-46a7-acee-fd335cd935ea" />



## Method

- MOG2 background subtraction, ROI masking and morphological filtering.
- CLAHE and intensity normalisation for illumination changes.
- Lucas–Kanade tracking and RANSAC affine camera alignment.
- Farneback optical flow and persistent, rule-based anomaly detection.
- Streamlit interface, YAML configuration, annotated video and automated tests.

<img width="1500" height="570" alt="image" src="https://github.com/user-attachments/assets/4b8cbe1d-9a89-44b1-a304-fd95b6642455" />


## Results

### Controlled synthetic benchmark

240 generated frames, including 210 evaluated frames and 40 obstruction frames.

| Metric | Baseline | Robust |
|---|---:|---:|
| Anomaly detection F1 | 56.86% | 97.44% |
| False alarm rate | 19.41% | 0.00% |
| Foreground IoU (non-jitter frames) | 65.86% | 88.61% |
| Processing FPS | 82.65 | 58.30 |

### Real-world evaluation — CDnet 2014 Highway

1,700 video frames processed, including 1,231 annotated frames.

| Metric | Baseline | Robust |
|---|---:|---:|
| Foreground IoU | 90.45% | 78.06% |
| Foreground F1 | 94.98% | 87.68% |
| Processing FPS | 75.93 | 61.18 |

The robust pipeline reduced false alarms on the controlled benchmark, while the baseline performed better on the fixed-camera highway sequence. FPS was measured on an Intel Mac and excludes I/O.

## Visualisations

### Events

<img width="1792" height="1120" alt="Screenshot 2026-12-14 at 12 42 54" src="https://github.com/user-attachments/assets/1cd65e42-ce41-4d8f-98a6-9de4e1b8b019" />

<img width="1792" height="1120" alt="Screenshot 2026-12-14 at 12 42 48" src="https://github.com/user-attachments/assets/8d1606f6-613e-4ec2-a8c0-7a0737018504" />


### Alarm event

<img width="1792" height="1120" alt="Screenshot 2026-12-14 at 12 44 22" src="https://github.com/user-attachments/assets/fd05b87b-a5ae-4e1c-bf3b-d9b774f29210" />


Green boxes indicate foreground regions during normal activity; red boxes indicate a scene-level alarm. The yellow rectangle defines the monitoring ROI.

## Getting started

Python 3.10 or 3.11 recommended.

```bash
python -m pip install -r requirements.txt
python evaluate.py
python -m pytest -q
streamlit run app.py
```

Open `demo.ipynb` for a notebook walkthrough.

For real-world evaluation, extract the Highway scene from [CDnet 2014](http://changedetection.net/) into `data/highway/`:

```bash
python video.py data/highway --out results/video_highway --baseline
python video.py data/highway --out results/video_highway_robust
```

To process a local video:

```bash
python video.py data/highway.mp4 --out results/video
```

## Limitations

CDnet results measure foreground segmentation, not real-world anomaly detection accuracy. The system uses a fixed ROI and rule-based scene alarms, not semantic accident recognition. It is a research prototype, not a safety-certified system.
