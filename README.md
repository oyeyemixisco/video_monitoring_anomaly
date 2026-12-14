# Robust Video Monitoring and Multicriteria Anomaly Detection

A CPU-based computer vision prototype for monitoring traffic scenes, detecting unusual foreground occupancy and motion, and investigating robustness to illumination changes and camera jitter.

## Method

- MOG2 background subtraction, ROI masking and morphological filtering.
- CLAHE and intensity normalisation for illumination changes.
- Lucas–Kanade tracking and RANSAC affine camera alignment.
- Farneback optical flow and persistent, rule-based anomaly detection.
- Streamlit interface, YAML configuration, annotated video and automated tests.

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

![Segmentation comparison](results/demo/examples.png)

![Anomaly score over time](results/demo/alarm_trace.png)

<!-- Add dashboard and normal/alarm screenshots here. -->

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

The synthetic benchmark was developed alongside the algorithm and uses a high-contrast obstruction. CDnet results measure foreground segmentation, not real-world anomaly detection accuracy. The system uses a fixed ROI and rule-based scene alarms, not semantic accident recognition. It is a research prototype, not a safety-certified system.
