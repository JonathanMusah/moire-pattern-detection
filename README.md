# 🔬 Moiré Pattern Detection & Neural Realism Transfer

> **Research Project** — Developing a neural transfer learning pipeline that generates photorealistic synthetic ID card images to train robust moiré pattern anti-spoofing detectors.

![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Status](https://img.shields.io/badge/status-active%20research-brightgreen)

---

## 📌 Overview

Screen-recapture attacks on identity verification systems can be detected by analyzing **moiré patterns** — the interference fringes that appear when a camera photographs a screen displaying a document image. Training robust detectors requires large, diverse datasets of realistic synthetic card images. However, standard synthetic images are **too clean** compared to real camera captures, causing trained models to fail in production.

This project develops a **two-stage neural realism pipeline** that transforms synthetic card images into photorealistic training samples, enabling more accurate moiré pattern detection.

---

## 🧠 Research Problem

Synthetic card images differ dramatically from real camera captures:

| Artifact | Deviation from Real |
|---|---|
| Sharpness (Laplacian) | **+152%** over-sharp |
| Noise profile | **+69%** wrong type (Gaussian vs. sensor) |
| High-frequency energy | **+237%** digital artifacts |
| Glare / specularity | **+1598%** unrealistic highlights |

**Impact**: Models trained on raw synthetic data achieve poor generalization on real moiré patterns from authentic camera captures.

---

## 🏗️ Architecture

### Stage 1 — Rule-Based Realism Pipeline (11-stage)

A calibrated image processing pipeline that applies photographic effects learned from ~50 real reference samples:

```
Raw Synthetic → LAB Color Transfer → Contrast Alignment → Shadow Overlay
→ Glare Overlay → Perspective Micro-Warp → Adaptive Lens Blur
→ Chromatic Aberration → Vignetting → White Balance Jitter
→ Poisson-Gaussian Noise → USM + JPEG Compression → Enhanced Output
```

### Stage 2 — Neural Transfer Learning (U-Net)

A trained encoder-decoder model that learns the optimal realism transformation end-to-end:

```
┌────────────────────────────────────────────────┐
│              U-Net Architecture                │
│                                                │
│  Encoder (4 levels)  →  Decoder (4 levels)     │
│  3→32→64→128→256        256→128→64→32→3        │
│         ╰── Skip Connections ──╯               │
│                                                │
│  • 3.69M parameters                            │
│  • Residual learning: σ(raw + Δ)               │
│  • Fully convolutional (any resolution)        │
│  • Instance normalization (batch-size-1 safe)   │
└────────────────────────────────────────────────┘
```

**Training Details**:
- **Data**: 245 synthetic→pipeline-enhanced image pairs
- **Patches**: 192×192 random crops
- **Loss**: L1 (1.0) + Perceptual VGG (0.5) + Style Gram (10.0)
- **Optimizer**: Adam, LR=0.0003, CosineAnnealingLR
- **Best checkpoint**: Epoch 25, loss = 0.1299

---

## 📊 Results

### Neural Model vs. Rule-Based Pipeline (60-sample evaluation)

| Metric | Raw Baseline | Neural Δ | Pipeline Δ | Winner |
|---|---|---|---|---|
| Blur (Laplacian var) | 304.9 | **+99.3%** | +78.6% | ✅ Neural |
| Noise (std) | 16.4 | **+91.2%** | +62.3% | ✅ Neural |
| High-freq energy | 5.4 | **+92.3%** | +62.1% | ✅ Neural |
| Gradient magnitude | 68.0 | **+85.5%** | +37.7% | ✅ Neural |
| FFT (mid-freq) | 3120.2 | **+92.3%** | +63.1% | ✅ Neural |
| Glare (bright %) | 4.3 | **+100.0%** | +79.6% | ✅ Neural |
| Shadow (dark %) | 14.2 | **+89.9%** | −5.2% ❌ | ✅ Neural |

**Neural wins 7 out of 7 metrics.**

### Weighted Realism Distance

| Method | Distance | Improvement |
|---|---|---|
| Raw (baseline) | 7.990 | — |
| Rule-Based Pipeline | 1.227 | 84.6% |
| **Neural Transfer** | **0.739** | **90.7%** |

> The neural model outperforms the hand-tuned pipeline by **39.7%** in weighted distance reduction.

---

## 🔑 Key Findings

1. **Neural Transfer Learning surpasses hand-crafted pipelines** — Despite being trained *on* pipeline outputs, the U-Net learned to avoid over-application of effects and found a better balance across all metrics.

2. **Shadow handling is critical** — The rule-based pipeline actually *worsened* shadow realism (−5.2%), while the neural model improved it by +89.9%.

3. **Memory-efficient inference** — A downscale-process-upscale strategy enables processing 3024×4032 images on a 16GB CPU system at 5.3 seconds/image.

4. **Stable batch-size-1 training** — Instance normalization + residual learning enables convergence without batch statistics.

---

## 🛠️ Technical Stack

- **Deep Learning**: PyTorch 2.x, VGG16 (perceptual loss)
- **Computer Vision**: OpenCV 4.13, scikit-image
- **Architecture**: U-Net with skip connections, instance norm
- **Analysis**: NumPy, SciPy (FFT), Plotly
- **Application**: Streamlit (interactive research tool)
- **Anti-Spoofing Baseline**: Minivision Silent-Face-Anti-Spoofing

---

## 🔒 Code Availability

> **Note**: This is an active research project. Source code, trained model weights, and datasets are not publicly available at this time. This repository serves as a showcase of the research methodology and results. Code will be released upon completion and publication.

---

## 📈 Future Directions

- **Cross-domain transfer**: Train on one card type → generalize to unseen card types
- **Conditional generation**: User-controlled realism parameters
- **Mobile inference**: Quantized models for on-device deployment
- **GAN comparison**: Adversarial training as an alternative to perceptual loss
- **Uncertainty quantification**: Bayesian U-Net variant for confidence estimation

---

## 👤 Author

**Jonathan Musah**

---

*This research explores the intersection of computer vision, neural style transfer, and document security. The goal is to improve anti-spoofing systems by generating higher-quality training data through learned photorealistic transformations.*
