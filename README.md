<div align="center">

# 🧠 Brain Tumor MRI Classification

### OpenCV preprocessing + CNNs, from a hand-built network to a fine-tuned EfficientNetB3

Classifies brain MRI scans as **glioma**, **meningioma**, **pituitary tumor**, or **normal**,
with a leak-free train / validation / test split.

[![Test accuracy](https://img.shields.io/badge/test%20accuracy-98.1%25-2ea44f?style=for-the-badge)](#-results)
[![Macro F1](https://img.shields.io/badge/macro%20F1-0.982-2ea44f?style=for-the-badge)](#-results)
[![MCC](https://img.shields.io/badge/MCC-0.974-2ea44f?style=for-the-badge)](#-results)
[![Images](https://img.shields.io/badge/images-21%2C672-blue?style=for-the-badge)](#-dataset)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Keras Tuner](https://img.shields.io/badge/Keras%20Tuner-Hyperband-D00000?logo=keras&logoColor=white)](https://keras.io/keras_tuner/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Kaggle](https://img.shields.io/badge/Trained%20on-Kaggle%20GPU-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vignxhhh/brain-tumor-mri-cnn/blob/main/brain_tumor_cnn_v3.ipynb)

[Results](#-results) · [Versions](#-how-the-model-improved-v1--v3) · [How it works](#%EF%B8%8F-how-it-works) · [OpenCV preprocessing](#-opencv-preprocessing) · [Dataset](#-dataset) · [Run it](#-run-it-yourself) · [Limitations](#%EF%B8%8F-limitations)

</div>

---

## 👋 At a glance

<table>
<tr>
<td width="25%" valign="top"><b>🎯 Task</b><br><br>Look at one brain MRI slice and say which of 4 classes it is: <b>glioma</b>, <b>meningioma</b>, <b>pituitary tumor</b> or <b>normal</b>.</td>
<td width="25%" valign="top"><b>🗂 Data</b><br><br><b>21,672</b> MRI images from <b>3,096</b> original scans (each scan plus 6 augmented copies), from a public Kaggle dataset.</td>
<td width="25%" valign="top"><b>🛠 Approach</b><br><br><b>OpenCV</b> cleans and crops every scan, then <b>CNNs</b> learn to classify them: a hand-built CNN, a Keras Tuner search, then a fine-tuned <b>EfficientNetB3</b>.</td>
<td width="25%" valign="top"><b>🏁 Result</b><br><br><b>98.1%</b> accuracy (456 of 465) on held-out scans the model never saw, up from <b>94.0%</b> in v1.</td>
</tr>
</table>

```mermaid
flowchart LR
    A["🖼️ MRI scan"] --> B["🔬 OpenCV<br/>crop · denoise · contrast"] --> C["🧠 CNN<br/>EfficientNetB3"] --> D["📋 Prediction<br/>1 of 4 classes"]
    classDef step fill:#1f6feb22,stroke:#1f6feb
    class A,B,C,D step
```

> [!IMPORTANT]
> All reported scores come from **scans the model never saw during training, not even as a flipped or rotated
> copy**. Many public notebooks for this dataset split the files randomly, which leaks copies of test images into
> training and inflates accuracy. See [how the results are kept honest](#-how-the-model-improved-v1--v3).

---

## 📊 Results

**Final model: EfficientNetB3 fine-tuned at 300×300. 98.1% accuracy (456 of 465) on held-out original scans**
that were never seen in training in any form.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/results_by_version_dark.png">
  <img src="images/results_by_version_light.png" alt="Accuracy on 465 held-out test scans: v1 94.0%, tuned CNN 92.7%, EfficientNetB0 94.6%, v2.1 ensemble 94.8%, EfficientNetB3 98.1%">
</picture>

### All classification metrics: final model

| Metric | Original test scans (465) | All test images (3,255) |
|:--|:--:|:--:|
| **Accuracy** | **98.06%** | 98.03% |
| Error rate | 1.94% | 1.97% |
| Balanced accuracy | 98.34% | 98.23% |
| Precision (macro) | 0.981 | — |
| Recall / sensitivity (macro) | 0.983 | — |
| Specificity (macro) | 0.993 | — |
| F1 score (macro) | 0.982 | 0.982 |
| Cohen's kappa | 0.974 | — |
| Matthews correlation coefficient (MCC) | 0.974 | 0.973 |
| ROC-AUC (macro, one-vs-rest) | 0.998 | — |
| PR-AUC (macro) | 0.995 | — |
| Log loss | 0.128 | — |
| Top-2 accuracy | 99.6% | — |

**Per class** (original test scans)

| Class | Precision | Recall (sensitivity) | Specificity | F1 | ROC-AUC | PR-AUC | Scans |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|--:|
| 🔴 Glioma | 0.992 | 0.963 | 0.997 | 0.977 | 0.998 | 0.997 | 135 |
| 🟠 Meningioma | 0.964 | 0.971 | 0.985 | 0.967 | 0.996 | 0.993 | 137 |
| 🟢 Normal | 0.985 | **1.000** | 0.998 | 0.993 | 0.999 | 0.988 | 66 |
| 🔵 Pituitary | 0.985 | **1.000** | 0.994 | 0.992 | 1.000 | 1.000 | 127 |

Every normal and every pituitary scan in the test set was classified correctly. Glioma remains the hardest class
(96.3% recall), mostly because it can resemble meningioma.

**Confusion matrix** (original test scans; rows are the true class, columns the prediction)

<img src="images/v3_confusion_matrix.png" alt="EfficientNetB3 confusion matrix on 465 original test scans, in counts and row percentages">

Only **9 of 465** scans are misclassified: 5 gliomas called meningioma, and 4 meningiomas spread across the
other classes. **No tumor scan was predicted as normal**, the costliest kind of mistake.

<details>
<summary><b>📉 ROC and precision-recall curves</b> (click to expand)</summary>
<br>

<img src="images/v3_roc_pr_curves.png" alt="One-vs-rest ROC curves and precision-recall curves for each class">

Each curve hugs the top-left (ROC) or top-right (precision-recall) corner, meaning the model separates every class
from the rest at almost any threshold. The dashed diagonal is what random guessing would give.

</details>

> [!TIP]
> **New to these metrics?** Accuracy alone can hide problems when classes differ in size (the normal class has
> about half as many scans as the others). Balanced accuracy, macro F1 and MCC treat every class fairly, and all of
> them are above 0.97 here. Open the guide below for a plain-language explanation of each one.

<details>
<summary><b>📖 What each metric means</b> (click to expand)</summary>
<br>

Think of one class at a time, for example *glioma*. Every test scan is then a **true positive** (glioma, predicted
glioma), **false negative** (glioma, missed), **false positive** (not glioma, but predicted glioma) or **true
negative** (not glioma, correctly ruled out).

| Metric | Plain-language meaning | Here |
|:--|:--|:--:|
| **Accuracy** | Share of all scans classified correctly | 98.1% |
| **Precision** | When the model says "glioma", how often is it right? | 0.981 |
| **Recall (sensitivity)** | Of all real gliomas, how many did it find? The key number for not missing tumors | 0.983 |
| **Specificity** | Of all scans that are *not* glioma, how many did it correctly rule out? | 0.993 |
| **F1 score** | One number balancing precision and recall | 0.982 |
| **Balanced accuracy** | Average recall over the 4 classes; not inflated by the bigger classes | 98.3% |
| **Cohen's kappa** | Agreement with the true labels beyond lucky guessing (1 = perfect, 0 = chance) | 0.974 |
| **MCC** | Correlation between predictions and truth, using the whole confusion matrix (1 = perfect) | 0.974 |
| **ROC-AUC** | Chance the model ranks a random positive above a random negative, across all thresholds | 0.998 |
| **PR-AUC** | Precision-recall trade-off across thresholds; more telling than ROC-AUC for smaller classes | 0.995 |
| **Log loss** | How well the predicted *probabilities* match reality; lower is better | 0.128 |
| **Top-2 accuracy** | True class is among the model's two most likely guesses | 99.6% |

"Macro" means the metric is computed for each class and then averaged, so every class counts equally.

</details>

---

## 📈 How the model improved (v1 → v3)

Every version is scored on **the same 465 held-out original test scans** (same split, same seed). Click a version to open its notebook.

```mermaid
flowchart LR
    V1["<b>v1</b><br/>Hand-designed CNN<br/>224px<br/><b>94.0%</b>"]
    V2A["<b>v2</b><br/>Keras Tuner search<br/>30 CNN configurations<br/><b>92.7%</b>"]
    V2B["<b>v2</b><br/>EfficientNetB0<br/>transfer learning, 224px<br/><b>94.6%</b>"]
    V21["<b>v2.1</b><br/>Ensemble + TTA<br/>of v1 and v2 models<br/><b>94.8%</b>"]
    V3["<b>v3 ✅</b><br/>EfficientNetB3<br/>300px, stronger fine-tuning<br/><b>98.1%</b>"]
    V1 --> V2A
    V1 --> V2B
    V2A --> V21
    V2B --> V21
    V21 --> V3

    classDef base fill:#6e768122,stroke:#6e7681
    classDef miss fill:#d2992222,stroke:#d29922
    classDef ok fill:#1f6feb22,stroke:#1f6feb
    classDef win fill:#2ea44f33,stroke:#2ea44f,stroke-width:2px
    class V1 base
    class V2A miss
    class V2B,V21 ok
    class V3 win
```

| Version | What changed | Accuracy | Balanced acc. | Macro F1 | MCC |
|:--|:--|:--:|:--:|:--:|:--:|
| [**v1**](brain_tumor_cnn.ipynb) | Hand-designed CNN (4 conv blocks, 1.2M params), 224px | 94.0% | 94.8% | 0.944 | 0.918 |
| [**v2**](brain_tumor_cnn_v2.ipynb) | CNN architecture + hyperparameters searched with **Keras Tuner** | 92.7% | 92.7% | 0.929 | 0.901 |
| [**v2**](brain_tumor_cnn_v2.ipynb) | Transfer learning: **EfficientNetB0**, 224px | 94.6% | 95.0% | 0.949 | 0.927 |
| [**v2.1**](brain_tumor_cnn_v2_1_ensemble.ipynb) | Ensemble + test-time augmentation of the v1/v2 models | 94.8% | 95.2% | 0.951 | 0.930 |
| [**v3**](brain_tumor_cnn_v3.ipynb) | **EfficientNetB3 at 300px**, cosine LR schedule, label smoothing | **98.1%** | **98.3%** | **0.982** | **0.974** |

The v1 row comes from re-scoring the saved v1 model with the v2 evaluation code (the v1 notebook itself reports
macro F1 0.943 with its original evaluation).

<details>
<summary><b>🔧 Hyperparameter optimization with Keras Tuner (v2)</b></summary>
<br>

Keras Tuner's **Hyperband** algorithm trained **30 CNN configurations** (about 2 hours on a T4 GPU), keeping the
best by validation accuracy. The test set was never used during the search.

**How Hyperband saves time:** it starts many random configurations with a small training budget, keeps the best
third, gives those more epochs, and repeats. Weak configurations are dropped early, so the GPU time goes to the
promising ones.

```mermaid
flowchart TB
    A["🎲 Many random CNN configurations<br/>each trained for 3 epochs"] -->|"keep the best ⅓"| B["Survivors trained<br/>up to 7 epochs"]
    B -->|"keep the best ⅓"| C["Survivors trained<br/>up to 20 epochs"]
    C -->|"highest validation accuracy"| D["🏆 Best configuration"]
    D --> E["Retrained from scratch<br/>at full 224px resolution"]
    classDef s fill:#d0000022,stroke:#d00000
    class A,B,C,D,E s
```

| Hyperparameter | Searched | Best found |
|:--|:--|:--:|
| Convolution blocks | 3, 4, 5 | 5 |
| Filters in the first block (doubling per block) | 16, 32, 48 | 32 |
| Kernel size | 3×3, 5×5 | 3×3 |
| Conv layers per block | 1, 2 | 2 |
| Dropout after each block | 0.0 – 0.3 | 0.2 |
| Dense units | 128, 256, 512 | 128 |
| Dropout before the output | 0.2 – 0.5 | 0.2 |
| L2 weight decay | 0, 1e-5, 1e-4 | 1e-5 |
| Learning rate | 1e-4 – 3e-3 (log) | 1.6e-4 |
| Optimizer | Adam, AdamW | Adam |
| Batch size | 16, 32, 64 | 64 |

<img src="images/tuner_top10.png" alt="Validation accuracy of the 10 best Keras Tuner configurations, from 91.8% down to 81.7%">

The ten best configurations ranged from **91.8% down to 81.7%** validation accuracy at 128px, so the choice of
architecture and hyperparameters made a 10-point difference.

**Finding:** the tuned CNN (92.7%) did not beat the hand-designed v1 (94.0%). To save GPU time the search ran
on 128×128 images, and the configuration that won at 128px did not transfer to 224px. This shows that the v1
design was already well suited to the data, and that resolution matters more than layer counts here.

</details>

<details>
<summary><b>🏆 What made v3 work</b></summary>
<br>

```mermaid
flowchart LR
    IN["MRI scan<br/>300×300 gray"] --> AUG["Augment +<br/>3 channels"] --> B3["EfficientNetB3<br/>pretrained"] --> GAP["Pool +<br/>dropout"] --> OUT["Softmax<br/>4 classes"]
    classDef pre fill:#8957e522,stroke:#8957e5
    classDef net fill:#2ea44f22,stroke:#2ea44f
    class IN,AUG pre
    class B3,GAP,OUT net
```

```mermaid
flowchart LR
    P1["<b>Phase 1</b><br/>Backbone frozen<br/>train only the new head<br/>Adam, lr 1e-3, 5 epochs"] --> P2["<b>Phase 2</b><br/>Unfreeze the backbone<br/>BatchNorm stays frozen<br/>AdamW, cosine decay from 1e-4<br/>label smoothing 0.1"] --> P3["<b>Early stopping</b><br/>on validation accuracy<br/>best epoch restored"]
    classDef p fill:#1f6feb22,stroke:#1f6feb
    class P1,P2,P3 p
```

- **Bigger pretrained network:** EfficientNetB3 (10.8M parameters) instead of B0, starting from ImageNet weights.
- **Higher resolution:** 300×300, B3's native size, keeps more fine tumor texture than 224×224.
- **Two-phase fine-tuning:** train a new head with the backbone frozen, then fine-tune the whole network with
  AdamW, a cosine-decaying learning rate and BatchNorm layers frozen.
- **Label smoothing (0.1)** keeps the model from becoming over-confident, which improves calibration (log loss).
- Training stopped at the best validation epoch (22) and took about 2.4 hours on a Kaggle T4 GPU.

<img src="images/v3_training_curves.png" alt="EfficientNetB3 training and validation accuracy and loss over 35 epochs">

The dotted line marks the switch from phase 1 to phase 2. Accuracy jumps from about 79% to 94% as soon as the
backbone is unfrozen, then validation accuracy levels off around 97%. Loss stays above zero by design because of
label smoothing.

An ensemble of B3 with the earlier models, chosen on the validation set, matched B3 on the original test scans
(98.06%) and was slightly better on all test images (98.2%). B3 alone is kept as the final model because it is
simpler and does nearly all the work.

</details>

<details>
<summary><b>🛡️ How the results are kept honest</b></summary>
<br>

```mermaid
flowchart TB
    D[("21,672 images<br/>3,096 scans")] --> S{"Split by<br/>scan ID"}
    S --> TR["📚 Train · 70%<br/>15,169 images"]
    S --> VA["🧪 Validation · 15%<br/>3,248 images"]
    S --> TE["🔒 Test · 15%<br/>3,255 images<br/>465 original scans"]
    TR --> U1["Model weights<br/>are learned here"]
    VA --> U2["Early stopping · Keras Tuner<br/>ensemble selection<br/>all decisions made here"]
    TE --> U3["Scored once per model<br/>at the very end"]
    classDef tr fill:#1f6feb22,stroke:#1f6feb
    classDef va fill:#d2992222,stroke:#d29922
    classDef te fill:#2ea44f22,stroke:#2ea44f
    class TR,U1 tr
    class VA,U2 va
    class TE,U3 te
```

- **Leak-free split:** every augmented copy of a scan stays in the same split as its original (details below).
- **Test set used once per model:** early stopping, hyperparameter search and ensemble selection all use the
  **validation set**. Choosing anything by test score would inflate the result.
- **Same test set for every version**, so the v1 → v3 improvement is a fair comparison.
- **Original scans only** is the headline number, since augmented copies of a test scan are not independent images.

</details>

<details>
<summary><b>v1 baseline results (hand-designed CNN)</b></summary>
<br>

| Evaluated on | Images | Accuracy | Macro F1 |
|:--|--:|:--:|:--:|
| **Original scans only** (never seen in training in any form) | 465 | **94.0%** | **0.943** |
| All test images (originals + their augmented copies) | 3,255 | 92.7% | 0.930 |

<table>
<tr>
<td width="50%" valign="top">

**Per-class performance** (all test images)

| Class | Precision | Recall | F1 |
|:--|:--:|:--:|:--:|
| 🔴 Glioma | 0.940 | 0.887 | 0.912 |
| 🟠 Meningioma | 0.896 | 0.915 | 0.905 |
| 🟢 Normal | 0.926 | **0.970** | 0.947 |
| 🔵 Pituitary | **0.949** | 0.961 | **0.955** |

**Takeaways**
- Normal scans are recognised most reliably (97% recall).
- Most mistakes are **glioma ↔ meningioma**, two tumor types that can look alike on MRI.
- The costliest error is glioma predicted as normal: **23 of 945** glioma test images (2.4%).

</td>
<td width="50%" valign="top">

<img src="images/confusion_matrix.png" alt="Confusion matrix on the test set">

</td>
</tr>
</table>

<details>
<summary><b>📈 Training curves</b> (click to expand)</summary>
<br>

<img src="images/training_curves.png" alt="Training and validation accuracy and loss">

Training ran for **34 epochs** on a Kaggle T4 GPU before early stopping restored the best weights. Validation
accuracy settles around 93%, close to training accuracy, so the model is not badly overfitting. The early
spikes in validation loss are typical of BatchNorm networks in their first epochs.

</details>

<details>
<summary><b>🔍 Example predictions</b> (click to expand)</summary>
<br>

<img src="images/sample_predictions.png" alt="Example test predictions; green is correct, red is wrong">

Green titles are correct predictions; red titles are wrong. Each title shows the model's confidence.

</details>

</details>

---

## ⚙️ How it works

```mermaid
flowchart TB
    subgraph S1["① Data"]
        direction LR
        A[("21,672 MRI images<br/>4 classes")] --> B["Group the 6 augmented<br/>copies with each original"] --> C{"Split by scan ID<br/>70 / 15 / 15"}
    end
    subgraph S2["② OpenCV preprocessing"]
        direction LR
        D["Grayscale +<br/>denoise"] --> E["Find head contour<br/>+ crop"] --> F["CLAHE contrast<br/>+ resize 224 or 300px"]
    end
    subgraph S3["③ CNNs"]
        direction LR
        G["v1 CNN → Keras Tuner<br/>→ EfficientNetB3"] --> H["Train<br/>early stopping · LR schedule"] --> I["Evaluate<br/>98.1% on held-out scans"]
    end
    S1 --> S2 --> S3

    classDef data fill:#1f6feb22,stroke:#1f6feb
    classDef cv fill:#8957e522,stroke:#8957e5
    classDef cnn fill:#2ea44f22,stroke:#2ea44f
    class A,B,C data
    class D,E,F cv
    class G,H,I cnn
```

| Stage | Details |
|:--|:--|
| **Split** | 70% train / 15% validation / 15% test, stratified by class and grouped by **original scan**: 15,169 / 3,248 / 3,255 images |
| **Preprocessing** | OpenCV pipeline (below) → grayscale, 224 × 224 (v1, v2) or 300 × 300 (v3), pixels scaled to [0, 1] |
| **Final model (v3)** | EfficientNetB3 (ImageNet weights), grayscale repeated to 3 channels → Global Average Pooling → Dropout(0.4) → Softmax(4) |
| **Baseline model (v1)** | 4 blocks of (Conv 3×3 → BatchNorm → ReLU) ×2 → MaxPool → Dropout, with 32 → 64 → 128 → 256 filters, then Global Average Pooling → Dense(256) → Dropout(0.4) → Softmax(4) |
| **Training (v3)** | Head first (Adam 1e-3, 5 epochs), then full fine-tuning (AdamW, cosine decay from 1e-4, label smoothing 0.1, BatchNorm frozen), class weights, early stopping on validation accuracy |
| **Training (v1)** | Adam (lr 1e-3), sparse categorical cross-entropy, balanced class weights, on-the-fly flip / rotation / zoom, EarlyStopping (patience 8), ReduceLROnPlateau, ModelCheckpoint |
| **Evaluation** | Reported on all test images **and** on original scans only |

<details>
<summary><b>🛡️ Why split by scan ID? (avoiding data leakage)</b></summary>
<br>

The dataset stores every original scan together with **6 augmented copies**: brightened (`_BR_`), darkened (`_DA_`),
horizontally flipped (`_HF_`), rotated (`_RO_`), salt-and-pepper noise (`_SP_`) and vertically flipped (`_VF_`).

If the files are split at random, a flipped copy of a test scan can end up in the training set. The model then
scores well on test images it has effectively already seen, and the reported accuracy is higher than it would be
on new patients. Many public notebooks for this dataset make this mistake.

This project gives every file a **scan ID** (`P_100_HF_.jpg` → `pituitary_tumor/P_100`) and splits the
**scan IDs**, so all 7 versions of a scan always land in the same split. An assertion in the notebook fails if any
scan appears in two splits.

```mermaid
flowchart LR
    subgraph BAD["❌ Random file split: leaks"]
        direction TB
        a1["P_100.jpg<br/>original"] --> t1["Test set"]
        a2["P_100_HF_.jpg<br/>flipped copy"] --> r1["Train set"]
    end
    subgraph GOOD["✅ Split by scan ID: this project"]
        direction TB
        b0["Scan P_100<br/>original + 6 copies"] --> t2["All 7 files go<br/>to the same split"]
    end
    BAD ~~~ GOOD
    classDef bad fill:#f8514922,stroke:#f85149
    classDef good fill:#2ea44f22,stroke:#2ea44f
    class a1,a2,t1,r1 bad
    class b0,t2 good
```

</details>

<details>
<summary><b>🧱 v1 CNN architecture</b></summary>
<br>

```
Input (224, 224, 1)
├─ RandomFlip · RandomRotation(0.05) · RandomZoom(0.1)        ← training-time augmentation
├─ Block 1: [Conv2D(32)  → BN → ReLU] ×2 → MaxPool → Dropout(0.10)
├─ Block 2: [Conv2D(64)  → BN → ReLU] ×2 → MaxPool → Dropout(0.15)
├─ Block 3: [Conv2D(128) → BN → ReLU] ×2 → MaxPool → Dropout(0.20)
├─ Block 4: [Conv2D(256) → BN → ReLU] ×2 → MaxPool → Dropout(0.25)
├─ GlobalAveragePooling2D
├─ Dense(256, ReLU) → Dropout(0.40)
└─ Dense(4, Softmax)                                           → glioma | meningioma | normal | pituitary

Total parameters: 1,241,380
```

Global average pooling replaces a large Flatten + Dense layer, which keeps the parameter count small and reduces
overfitting.

</details>

---

## 🔬 OpenCV preprocessing

Raw scans have a lot of empty background and come in different sizes (mostly 224×224 and 512×512, plus a few
others). Some contain salt-and-pepper noise, and brightness varies. Every image goes through this OpenCV pipeline
before it reaches the CNN:

<img src="images/opencv_steps.png" alt="OpenCV preprocessing steps for one scan per class">

<details>
<summary><b>Step-by-step breakdown</b></summary>
<br>

| # | Step | OpenCV | Why |
|:-:|:--|:--|:--|
| 1 | Read as grayscale | `cv2.imread(path, cv2.IMREAD_GRAYSCALE)` | MRI is single-channel; three identical RGB channels waste memory |
| 2 | Remove noise | `cv2.medianBlur` | Removes salt-and-pepper dots while keeping edges sharp |
| 3 | Blur for masking | `cv2.GaussianBlur` | Smooths the image so the head outline comes out as one clean shape |
| 4 | Threshold | `cv2.threshold` | Pixels brighter than the background (measured from the image border) + 15 become the head mask |
| 5 | Clean the mask | `cv2.morphologyEx` (open, close) | *Open* removes specks; *close* fills gaps so the head is one solid blob |
| 6 | Find the head | `cv2.findContours` | The largest external contour is the head |
| 7 | Crop | `cv2.boundingRect` + slicing | Cuts away background so the head fills the frame |
| 8 | Boost contrast | `cv2.createCLAHE` | Local histogram equalisation makes tumor boundaries stand out |
| 9 | Resize | `cv2.resize(..., interpolation=cv2.INTER_AREA)` | Every image becomes 224×224 (300×300 for v3); `INTER_AREA` is best for shrinking |

The threshold adapts to each image's own background level, so brightened scans (grey background instead of black)
are still cropped correctly. If no head outline is found, the full image is used instead of failing.

</details>

<details>
<summary><b>Raw vs. preprocessed samples</b></summary>
<br>

<img src="images/samples_raw_vs_opencv.png" alt="Raw scans next to their OpenCV-preprocessed versions">

</details>

---

## 🗂 Dataset

[**Brain MRI images dataset**](https://www.kaggle.com/datasets/babaraliuser/brain-mri-images-dataset) by Babar Ali on Kaggle.

| Class | Images | Original scans |
|:--|--:|--:|
| Glioma tumor | 6,307 | 901 |
| Meningioma tumor | 6,391 | 913 |
| Normal | 3,066 | 438 |
| Pituitary tumor | 5,908 | 844 |
| **Total** | **21,672** | **3,096** |

The normal class is about half the size of the others; balanced class weights correct for this during training.
The images are **not** included in this repository. Download them from Kaggle.

<details>
<summary><b>Class balance chart</b></summary>
<br>

<img src="images/class_balance.png" alt="Images and original scans per class">

</details>

---

## 🚀 Run it yourself

<details open>
<summary><b>Option 1: Kaggle (easiest, free GPU)</b></summary>
<br>

1. Import a notebook into a new Kaggle notebook: `brain_tumor_cnn_v3.ipynb` for the final model, or
   `brain_tumor_cnn.ipynb` for the v1 baseline.
2. **Add Input** → search *Brain MRI images dataset* (Babar Ali) → **+**.
3. **Settings → Accelerator → GPU T4 x2**, and **Internet On** (v3 downloads the EfficientNetB3 weights).
4. **Save Version → Save & Run All (Commit)** so it runs in the background. The first cell finds the dataset
   automatically. v3 takes about 2.5 hours; v1 about 1.5 hours.

The v2, v2.1 and v3 notebooks can also load the earlier models (attach them as inputs) to include them in their
comparisons and ensembles; each notebook's introduction lists the inputs it uses.

</details>

<details>
<summary><b>Option 2: Google Colab</b></summary>
<br>

1. Click **Open in Colab** at the top and set **Runtime → Change runtime type → GPU**.
2. Download the dataset from Kaggle (manually, or with the [Kaggle API](https://github.com/Kaggle/kaggle-api)) and unzip it into the Colab working folder.
3. Run all cells. The setup cell searches for the `glioma_tumor` folder wherever you unzipped it.

</details>

<details>
<summary><b>Option 3: Your own machine</b></summary>
<br>

```bash
git clone https://github.com/vignxhhh/brain-tumor-mri-cnn.git
cd brain-tumor-mri-cnn
pip install -r requirements.txt

# download the dataset from Kaggle and unzip it so the class folders are under data/mri/
jupyter notebook brain_tumor_cnn_v3.ipynb
```

A GPU is strongly recommended. On a CPU, set the environment variable `IMG_SIZE=128` to speed things up.

</details>

<details>
<summary><b>Use the trained model without retraining</b></summary>
<br>

`models/best_model.keras` (15 MB) is the trained **v1** network. The v3 EfficientNetB3 model is too large for
this repository; running `brain_tumor_cnn_v3.ipynb` produces it as `efficientnetb3_final.keras`. To classify a new scan, run the notebook's preprocessing
and prediction cells and then:

```python
from tensorflow import keras
model = keras.models.load_model("models/best_model.keras")

label, scores = predict_image("path/to/scan.jpg", model)   # applies the same OpenCV preprocessing
print(label, scores)
```

Each model expects images preprocessed exactly as in its training (OpenCV crop + CLAHE, grayscale, 224×224 for
v1 or 300×300 for v3).

</details>

---

## 📁 Repository structure

```
brain-tumor-mri-cnn/
├── brain_tumor_cnn.ipynb                 # v1: data → OpenCV → hand-designed CNN → evaluation (with Kaggle outputs)
├── brain_tumor_cnn_v2.ipynb              # v2: Keras Tuner search, all metrics, EfficientNetB0 comparison
├── brain_tumor_cnn_v2_1_ensemble.ipynb   # v2.1: ensembles + test-time augmentation, chosen on validation
├── brain_tumor_cnn_v3.ipynb              # v3 (final): EfficientNetB3 at 300px + ensemble comparison
├── models/
│   └── best_model.keras                  # trained v1 model
├── images/                               # figures used in this README
├── requirements.txt
└── README.md
```

---

## ⚠️ Limitations

> [!WARNING]
> This is a student learning project and **not a medical device**. It must not be used to diagnose anyone.

- Results come from **one dataset**. Scans from other hospitals, MRI machines or imaging protocols may score lower.
- **Glioma and meningioma** are the hardest pair to separate; glioma has the lowest recall (96.3%) in the final model.
- The test set has 465 original scans, so each scan is worth about 0.2 percentage points of accuracy.
- Each prediction looks at a single 2D slice, not a full 3D MRI volume.

---

<div align="center">

**Built by [Vigneshwar](https://github.com/vignxhhh)** · Computer Engineering, Arizona State University

If this project was useful or interesting, consider giving it a ⭐

</div>
