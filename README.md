# Solar Panel Snow Coverage Estimation

Two simple algorithms to estimate **snow coverage (%)** on solar panels from images using **YOLO OBB detections**.

### Background (why two algorithms in this repo?)

This repository includes two different approaches to compute snow coverage:

- **Approach 1 (geometry/overlap)**: convert OBB detections into masks and compute an *area ratio* from mask overlap. This is less tied to pixel brightness, but depends on correct SP/USP predictions.
- **Approach 2 (appearance/intensity)**: detect panels, then classify snow pixels inside each panel ROI using a fixed grayscale threshold. This needs only panel detections, but is sensitive to illumination/exposure.

## Approach 1 (in `Approach1.py`) — Two-Class OBB + Mask Overlap

**Classes**:
- **SP**: solar panel region labeled as *snow-covered* by the 2-class detector.
- **USP**: solar panel region labeled as *uncovered / clear* by the 2-class detector.

Idea: detect **SP** and **USP** with a 2-class OBB model, rasterize them to masks, then compute how much of each SP region overlaps USP.

```text
[Image]
   |
   v
[YOLO OBB (2 classes: SP, USP)]
   |                     |
   v                     v
[SP OBBs]            [USP OBBs]
   |                     |
   v                     v
[SP masks]            [USP masks]
          \           /
           v         v
   [Overlap area per SP:  |SP ∩ (USP1 ∪ USP2 ∪ ...)| ]
                     |
                     v
        [fraction = overlap / |SP|  -> per-panel value]
                     |
                     v
            [average over panels -> per-image %]
```

### Snow percentage calculation (per detected panel)

For each SP mask \(M_{sp}\) and USP masks \(M_{usp,i}\):

- **Overlap mask**: \(M_{ov} = M_{sp} \\cap (\\cup_i M_{usp,i})\)
- **Overlap fraction**: \(f = \\frac{|M_{ov}|}{|M_{sp}|}\)

In the code, this fraction is what gets computed for each SP. If you want **snow coverage** and your USP class represents the *uncovered/clear* region, then:

- **Snow fraction**: \(s = 1 - f\)
- **Snow %**: \(100 \\times s\)

## Approach 2 (in `Approach2.py`) — Single-Class OBB + Pixel Intensity

Idea: detect panels with a 1-class OBB model, extract each panel ROI via its mask, then classify “snow pixels” by brightness in grayscale.

```text
[Image]
   |
   v
[YOLO OBB (1 class: panel)]
   |
   v
[Panel OBBs -> panel masks]
   |
   v
[ROI = image masked by panel mask]
   |
   v
[Grayscale ROI]
   |
   v
[Snow pixels = gray > 180]
   |
   v
[Snow % = (#snow pixels in panel) / (#panel pixels) * 100]
   |
   v
[average over panels -> per-image %]
```

### Snow percentage calculation (per detected panel)

- \(N_{snow} = \\#\\{p \\in ROI : gray(p) > 180\\}\)
- \(N_{panel} = \\#\\{p \\in ROI : p \\text{ is inside panel mask}\\}\)
- **Snow %** \(= 100 \\times \\frac{N_{snow}}{N_{panel}}\)

## Results figure

![Snow Coverage Results](SCP.jpeg)

## Run

```bash
python Approach1.py
python Approach2.py
```
