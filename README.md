# MVPushup — Push-Up Repetition Counter

---

## Overview

A video-based push-up repetition counter that takes an MP4 clip and outputs a single integer: the number of completed push-ups in the video. Two approaches were developed and compared, progressing from a raw-pixel CNN baseline to a pose-based GRU model that achieved **92.21% accuracy** on the full dataset.

---

## Results

### Final Model (Approach 2 — YOLOv8-Pose + GRU)

| Metric | Score |
|---|---|
| Exact Accuracy | 80% (validation) / **92.21%** (full dataset) |
| MAE | ~0.38 |
| RMSE | ~0.67 |
| Off-by-one Accuracy | 93.3% |
| Total inference time (77 videos) | 222.42s |
| Avg latency per video | 2475.6ms |

### Comparison: Approach 1 vs Approach 2

| Metric | Approach 1 (CNN, raw frames) | Approach 2 (YOLOv8 + GRU) |
|---|---|---|
| Exact Accuracy | 40% | **80%** (val) |
| MAE | ~0.71 | **~0.38** |
| RMSE | ~0.88 | **~0.67** |
| Off-by-one Accuracy | 93% | 93% |
| Training time | ~4.5 hrs (T4) | Within 5 hr constraint |
| Epochs | 200 | 500 |

---

## Approach Summary

### Approach 1 — End-to-End CNN on Raw Frames

A two-stage network trained directly on video frames, requiring the model to jointly learn body appearance, motion structure, and rep counting from pixels alone.

**Pipeline:**
1. Uniformly sample 64 frames per video, resized to 112x112
2. Extract spatial features with a 3-layer 2D CNN backbone (32 → 64 → 128 channels) with max pooling
3. Temporally pool features across frames into a fixed-length vector
4. Regress pushup count through a 2-layer MLP head (128 → 64 → 1)
5. At inference, round the scalar output to the nearest integer

**Loss:** L1 (MAE) — chosen for natural interpretability on a counting task

**Outcome:** The model learned the periodic structure of push-ups (93% off-by-one accuracy) but struggled with exact count precision (40% exact accuracy). Raw pixels forced simultaneous learning of body detection, pose understanding, and counting, which was too much for a small dataset.

---

### Approach 2 — YOLOv8-Pose Keypoints + GRU (Final Model)

Separates body understanding from rep counting by using a pretrained pose estimator to extract structured motion, then training a lightweight temporal model on keypoint trajectories only.

**Pipeline:**
1. For each sampled frame, run **YOLOv8-Pose** to extract 17 body keypoints as normalised (x, y) coordinates in [0, 1] — producing a (17, 2) array per frame
2. Resample videos to fixed FPS and pad to fixed length T=160, filling missing detections with zeros
3. Flatten each frame's keypoints to (T, 34) and feed into a **GRU** to capture temporal joint trajectories
4. Pass the final GRU hidden state through a small MLP regression head to output a scalar count
5. At inference, round to the nearest integer

**Key insight:** By decoupling perception (YOLOv8) from counting (GRU), the model only needs to learn how joints move over time, not what a person looks like. This makes the problem dramatically simpler and more robust to viewpoint, lighting, and occlusion.

---

## Dataset

| Property | Value |
|---|---|
| Total videos | 77 |
| Push-up count range | 1 to 7 |
| Frame count | min=96, max=325, mean=205.8 |
| FPS | min=23.23, max=59.43, mean=26.34 |
| Resolutions | 1920x1080 (45), 1280x720 (23), 960x960 (5), others |

**Notable characteristics:**
- No samples for 0 or 8–10 push-ups in training data
- Highly imbalanced: 34 videos with 3 reps, only 1 video each for 1 and 7 reps
- Variable aspect ratios, frame rates, and viewpoints
- Some videos contain partial occlusion (subject not fully visible)

**Why regression and not classification:** Classification requires every class to be observed during training and is structurally bounded at 10. Regression treats count as a continuous quantity that can generalise beyond the observed range (1–7).

---

## Hardware Constraints

| Constraint | Requirement | Met |
|---|---|---|
| Training time | ≤ 5 hours on T4 GPU | Yes (Approach 1: ~4.5 hrs) |
| Training RAM | ≤ 20GB | Yes |
| Inference RAM | ≤ 12GB | Yes |
| Inference speed | 100 frames in < 60s on T4 | Yes |
| Input | MP4, ≤ 1000 frames, one person | Yes |
| Output | Single integer, 0–10 | Yes |

---

## Repository Structure

```
├── notebooks/
│   ├── training.ipynb          # Model Training Notebook (Approach 1 and 2)
│   └── inference.ipynb         # Model Inference Notebook
├── src/
│   ├── dataset.py              # Video loading, frame sampling, DataLoader
│   ├── models/
│   │   ├── approach1.py        # CNN backbone + MLP regression head
│   │   └── approach2.py        # YOLOv8-Pose feature extraction + GRU + MLP head
│   ├── train.py                # Training loop, L1 loss, metrics logging
│   ├── evaluate.py             # MAE, RMSE, exact accuracy, off-by-one accuracy
│   └── inference.py            # Single video inference with timing
├── configs/
│   ├── approach1.yaml          # Hyperparameters: batch=4, frames=64, epochs=200
│   └── approach2.yaml          # Hyperparameters: batch=4, T=160, epochs=500
├── checkpoints/
│   ├── approach1_best.pt       # Best Approach 1 checkpoint
│   └── approach2_best.pt       # Best Approach 2 checkpoint
├── data/
│   └── videos/                 # MP4 training videos (not included in repo)
├── report/
│   └── MV_Project_Report.pdf
└── README.md
```

---

## Installation

```bash
git clone https://github.com/swastiksharma/mvpushup
cd mvpushup

pip install torch torchvision
pip install ultralytics          # YOLOv8-Pose
pip install opencv-python numpy matplotlib
```

---

## Usage

### Training

```bash
# Approach 1: CNN on raw frames
python src/train.py --config configs/approach1.yaml --data data/videos/

# Approach 2: YOLOv8-Pose + GRU (final model)
python src/train.py --config configs/approach2.yaml --data data/videos/
```

### Inference on a single video

```bash
python src/inference.py --video path/to/video.mp4 --model checkpoints/approach2_best.pt
# Output: Predicted push-up count: 4
```

### Evaluate on a dataset

```bash
python src/evaluate.py --data data/videos/ --model checkpoints/approach2_best.pt
```

---

## Training Configuration

### Approach 1
- Batch size: 4
- Frames per video (uniform sample): 64
- Frame resolution: 112 x 112
- Epochs: 200
- Validation split: 0.2
- Loss: L1

### Approach 2
- Batch size: 4
- Max frame length (T): 160
- Frame resolution: 112 x 112
- Epochs: 500
- Validation split: 0.2
- Loss: L1
- Pose model: YOLOv8-Pose (17 keypoints, normalised to [0,1])
- Temporal model: GRU

---

## Design Decisions

**Regression vs classification:** Regression was chosen because the training set contains no samples for 0 or 8–10 push-ups. Classification would be structurally unable to predict unseen classes, whereas regression can potentially generalise beyond the observed range.

**Unconstrained output during training:** The regression head uses no activation on the final neuron, allowing the model to predict values outside [0, 10] during training. The output is only rounded to an integer at evaluation time. This avoids clipping gradients near the boundaries and gives the optimiser more freedom.

**L1 over L2 loss:** L1 loss maps directly to MAE, which is the most interpretable metric for a counting task (how many push-ups off is the prediction?). L2 would over-penalise large errors, which matters less here than consistent near-correct predictions.

**Pose separation (Approach 2):** The key insight is that push-up counting is fundamentally about joint geometry and motion, not appearance. Background, clothing, and lighting are irrelevant. A pretrained pose model filters all of this out, leaving only the structured signal the GRU needs to learn.

---

## Limitations

- Training data only covers 1–7 push-ups; generalisation to 8–10 is not guaranteed
- YOLOv8-Pose may fail to detect keypoints when the subject is heavily occluded or viewed from unusual angles
- The model was trained and evaluated on a single-person constraint; multi-person videos are not supported
- Inference latency (avg 2.5s per video) depends on YOLOv8 pose estimation speed, which dominates the pipeline

---

## References

- Jocher et al., *YOLOv8*, Ultralytics, 2023
- Cho et al., *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation* (GRU), EMNLP 2014
