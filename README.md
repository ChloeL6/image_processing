# Wafer Map Defect Classification with a CNN

A step-by-step record of building a CNN (PyTorch) that classifies synthetic wafer defect maps into 9 patterns.

**Classes:** Center, Donut, Edge-Local, Edge-Ring, Local, Scratch, Random, Near-full, none

**Result:** 94.4% test accuracy (85/90). Eight classes were perfect; all 5 errors were Scratch.



## Data encoding

Each wafer map is a 2D grid of die values:

| Value | Meaning | Color in plots |
|---|---|---|
| 0 | Outside the wafer | dark blue |
| 1 | Passing die | green |
| 2 | Defective die | yellow |


## Step 1: Generate the dataset

`generate_wafer_patterns.py` creates 100 wafers per class (900 total), with a random grid size of 40 to 64 dies per wafer.

Output in `wafer_dataset/`:

```
wafer_dataset/
├── Center/ ... none/      # 100 PNGs per class
├── maps.npy               # 900 wafer grids (object array, different sizes)
├── labels.npy             # 900 class names, same order as maps.npy
└── montage.png            # one example per class
```

How each pattern is built (all start from a circular wafer mask plus sparse noise):

| Pattern | Generation rule |
|---|---|
| Center | Small, slightly off-center ellipse of defects |
| Donut | Dies between an inner and outer radius fail |
| Edge-Local | Ellipse placed near the wafer boundary |
| Edge-Ring | Thin band at the outer edge |
| Local | Rotated ellipse, often cut into a crescent |
| Scratch | 1 to 3 curved lines (Bezier curves) |
| Random | Very high noise density (25 to 50%) |
| Near-full | Almost every die defective (90 to 98%) |
| none | Only very sparse noise |



## Step 2: Load and inspect the data



## Step 3: Preprocess

Four parts: resize, encode labels, shape the data, sanity check.

**Why resize, not pad:** every wafer is a circle filling its grid. Resizing keeps that true for all samples and keeps pattern proportions. Padding would make the wafer's size a misleading signal. Resizing up to the largest size with nearest-neighbor interpolation never blends values and does not erase thin scratches.



## Step 4: Split 80/10/10

Stratified, with a fixed seed. The second split uses `1/9` because the validation set should be 10% of the *original* data, which is one ninth of what remains after removing the test set.

Expected sizes: 720 / 90 / 90, with 80 / 10 / 10 wafers per class.

Rules to keep the evaluation honest:
- The test set is used once, at the very end.
- Any data augmentation is applied to the training set only.



## Step 5: Model

A small 3-block CNN. Kernel size 3 with padding 1 keeps the spatial size unchanged, so only pooling shrinks it.

| Block | Layers | Output shape |
|---|---|---|
| Input | | 1 x 64 x 64 |
| 1 | Conv(16), BatchNorm, ReLU, MaxPool | 16 x 32 x 32 |
| 2 | Conv(32), BatchNorm, ReLU, MaxPool | 32 x 16 x 16 |
| 3 | Conv(64), BatchNorm, ReLU, MaxPool | 64 x 8 x 8 |
| Classifier | Flatten, Linear(4096, 128), ReLU, Dropout(0.3), Linear(128, 9) | 9 |



## Step 6: Train

Settings: batch size 32, Adam, learning rate 1e-3, 20 epochs, cross-entropy loss.

What we observed:
- First-epoch loss near ln(9), about 2.2 (random guessing), then a fast drop.
- Training accuracy reached about 98.5%, validation accuracy about 93 to 95%.
- One validation spike at epoch 6, which recovered immediately. With only 90 validation wafers, each wafer is about 1.1 accuracy points, so the curves are jumpy.
- A mild train/validation gap, a sign of slight overfitting.



## Step 7: Evaluate on the test set

| Metric | Value |
|---|---|
| Test accuracy | 94.4% (85/90) |
| Perfect classes | Center, Donut, Edge-Local, Edge-Ring, Local, Near-full, Random, none |
| Scratch | 5/10 correct (3 predicted Edge-Local, 2 predicted none) |

Looking at the 5 misclassified wafers:
- About 3 were ambiguous labels, not model failures. The generator can draw a scratch that runs along or mostly outside the wafer edge, leaving a short stub that looks like an Edge-Local blob or like nothing at all.
- About 2 were real model misses (a clear thin line predicted as "none", and a clear thick scratch predicted as Edge-Local).
- With only 10 test wafers per class, the per-class numbers are rough estimates.



## Step 8: Improve (next steps)

In rough order of expected benefit:

1. **Fix the Scratch data.** Require a minimum number of defective dies, or keep the curve away from the wafer edge, so every Scratch label is a clear one. Optionally generate more Scratch samples than other classes.
2. **Augment the training set only.** Random 90-degree rotations and flips do not change the defect type of a wafer map. Never augment validation or test data.
3. **Tighten training.** Keep the weights from the best validation epoch, add a learning-rate scheduler to smooth spikes, and train a little longer once augmentation is on.
4. **Class weighting.** Give Scratch a higher weight in the loss.

**Important:** the test set has now been seen, including its specific mistakes. Make further decisions using the validation set, and report a final number on a fresh test set (new random seed) or with cross-validation.



## Requirements

```
numpy
matplotlib
scikit-learn
torch
```

