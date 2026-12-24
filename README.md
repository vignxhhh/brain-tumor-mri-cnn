<div align="center">

# 🧠 Brain Tumor MRI Classification

### OpenCV preprocessing · SMOTE class balancing · a fine-tuned EfficientNetB3 CNN

Classifies brain MRI scans as **glioma**, **meningioma**, **pituitary tumor** or **normal**,
with a leak-free, stratified 80 / 10 / 10 train / validation / test split. Pure Python, no notebooks.

[![Test accuracy](https://img.shields.io/badge/test%20accuracy-98.4%25-2ea44f?style=for-the-badge)](#-results)
[![Macro F1](https://img.shields.io/badge/macro%20F1-0.986-2ea44f?style=for-the-badge)](#-results)
[![MCC](https://img.shields.io/badge/MCC-0.978-2ea44f?style=for-the-badge)](#-results)
[![Fit](https://img.shields.io/badge/fit-good%20fit-2ea44f?style=for-the-badge)](#-over--or-underfitting)
[![Images](https://img.shields.io/badge/images-21%2C672-blue?style=for-the-badge)](#-dataset)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-8957e5)](https://imbalanced-learn.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Kaggle](https://img.shields.io/badge/Trained%20on-Kaggle%20GPU-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)

[Overview](#-overview) · [Results](#-results) · [SMOTE](#%EF%B8%8F-handling-class-imbalance-with-smote) · [Pipeline](#%EF%B8%8F-how-it-works) · [Run it](#-run-it-yourself) · [Versions](#-how-the-model-improved-v1--v4) · [Conclusion](#-conclusion)

</div>

---

## 📝 Overview

Brain tumors are diagnosed largely from MRI, and telling the main tumor types apart takes trained radiologists.
This project builds a deep learning classifier that looks at a single brain MRI slice and assigns it to one of
four classes: **glioma**, **meningioma**, **pituitary tumor** or **normal** (no tumor).

The work follows the complete machine learning workflow on a public Kaggle dataset of **21,672 MRI images**
(3,096 original scans, each with 6 augmented copies):

1. **Data split:** a stratified **80 / 10 / 10** split into training, validation and test sets, done by original
   scan, so no copy of a test scan can leak into training.
2. **OpenCV preprocessing:** denoising, automatic cropping to the head, CLAHE contrast enhancement and resizing.
3. **Class balancing with SMOTE:** the *normal* class has half as many scans as each tumor class, so SMOTE creates
   synthetic training scans until all four classes are equal. It is applied **after** the split and **only** to
   the training set.
4. **CNN training:** EfficientNetB3, a convolutional neural network pretrained on ImageNet, fine-tuned on the
   balanced training set, with the validation set used to monitor training and pick the best epoch.
5. **Evaluation:** every standard classification metric on the training, validation and test sets, plus a check
   for over- or underfitting.

The final model classifies **98.4% of the held-out test scans correctly (305 of 310)**, with perfect precision
and recall on the normal class, and passes the over/underfitting check as a **good fit**.

The whole project is plain Python in two files: the program, [`brain_tumor_classifier.py`](brain_tumor_classifier.py), and its unit tests.

---

## 👋 At a glance

<table>
<tr>
<td width="25%" valign="top"><b>🎯 Task</b><br><br>Look at one brain MRI slice and say which of 4 classes it is: <b>glioma</b>, <b>meningioma</b>, <b>pituitary tumor</b> or <b>normal</b>.</td>
<td width="25%" valign="top"><b>🗂 Data</b><br><br><b>21,672</b> MRI images from <b>3,096</b> scans, split <b>80 / 10 / 10</b> by scan, stratified by class.</td>
<td width="25%" valign="top"><b>🛠 Approach</b><br><br><b>OpenCV</b> cleans and crops each scan, <b>SMOTE</b> balances the training classes, and a fine-tuned <b>EfficientNetB3</b> CNN classifies.</td>
<td width="25%" valign="top"><b>🏁 Result</b><br><br><b>98.4%</b> accuracy (305 of 310) on held-out test scans; <b>100%</b> precision and recall on normal scans; <b>good fit</b>.</td>
</tr>
</table>

```mermaid
flowchart TB
    D[("Original dataset<br/>21,672 images · 3,096 scans")] --> S["Stratified split by scan"]
    S --> TR["📚 Training · 80%<br/>17,332 images"]
    S --> VA["🧪 Validation · 10%<br/>2,170 images"]
    S --> TE["🔒 Testing · 10%<br/>2,170 images"]
    TR --> SM["⚖️ Apply SMOTE<br/>→ 20,440 images"]
    SM --> MT["🧠 Model training<br/>EfficientNetB3"]
    VA -. "no SMOTE" .-> VT["Validation and<br/>final testing"]
    TE -. "no SMOTE" .-> VT
    MT --> PE["📊 Performance evaluation<br/>all metrics + fit check"]
    VT --> PE
    classDef tr fill:#1f6feb22,stroke:#1f6feb
    classDef va fill:#d2992222,stroke:#d29922
    classDef te fill:#2ea44f22,stroke:#2ea44f
    classDef sm fill:#8957e522,stroke:#8957e5
    class TR,MT tr
    class VA va
    class TE,VT te
    class SM sm
```

> [!IMPORTANT]
> **SMOTE is never applied before the split.** It only touches the training set; validation and test stay real,
> untouched scans. And because every scan's 6 augmented copies stay in the same split as the original, no version
> of a test scan is ever seen during training.

---

## 📊 Results

**Final model: EfficientNetB3 + SMOTE, fine-tuned at 300×300. 98.4% accuracy (305 of 310) on held-out original
test scans.**

<img src="images/v4/train_val_test_comparison.png" alt="Accuracy, balanced accuracy, macro F1 and MCC on training, validation and test original scans">

### All classification metrics

Original scans (the augmented copies of a scan are not independent images, so originals are the headline numbers).

| Metric | Training (2,476) | Validation (310) | **Test (310)** |
|:--|:--:|:--:|:--:|
| **Accuracy** | 99.96% | 98.71% | **98.39%** |
| Error rate | 0.04% | 1.29% | 1.61% |
| Balanced accuracy | 99.97% | 98.89% | **98.64%** |
| Precision (macro / weighted) | 0.9997 / 0.9996 | 0.986 / 0.987 | 0.986 / 0.984 |
| Recall / sensitivity (macro / weighted) | 0.9997 / 0.9996 | 0.989 / 0.987 | 0.986 / 0.984 |
| Specificity (macro) | 0.9999 | 0.996 | 0.994 |
| F1 score (macro / weighted) | 0.9997 / 0.9996 | 0.987 / 0.987 | **0.986** / 0.984 |
| Cohen's kappa | 0.9994 | 0.982 | 0.978 |
| Matthews correlation coefficient (MCC) | 0.9994 | 0.983 | **0.978** |
| ROC-AUC (macro / weighted, one-vs-rest) | 1.000 / 1.000 | 0.998 / 0.998 | 0.999 / 0.999 |
| PR-AUC (macro) | 1.000 | 0.996 | 0.997 |
| Log loss | 0.085 | 0.119 | 0.123 |
| Top-2 accuracy | 100% | 99.0% | 100% |

<details>
<summary><b>Same metrics on all images</b> (originals + augmented copies)</summary>
<br>

| Metric | Training (17,332) | Validation (2,170) | Test (2,170) |
|:--|:--:|:--:|:--:|
| Accuracy | 99.95% | 98.29% | 98.94% |
| Balanced accuracy | 99.96% | 98.16% | 98.94% |
| F1 (macro) | 0.9996 | 0.983 | 0.990 |
| Cohen's kappa | 0.9993 | 0.977 | 0.986 |
| MCC | 0.9993 | 0.977 | 0.986 |
| ROC-AUC (macro) | 1.000 | 0.998 | 0.998 |
| PR-AUC (macro) | 1.000 | 0.995 | 0.996 |
| Log loss | 0.085 | 0.127 | 0.114 |

Training scores use the real training images only; SMOTE's synthetic images are left out of every evaluation.

</details>

### Per class (test set, original scans)

| Class | Precision | Recall (sensitivity) | Specificity | F1 | ROC-AUC | PR-AUC | Scans |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|--:|
| 🔴 Glioma | 0.978 | 0.989 | 0.991 | 0.983 | 1.000 | 0.999 | 90 |
| 🟠 Meningioma | 0.989 | 0.957 | 0.995 | 0.972 | 0.999 | 0.998 | 92 |
| 🟢 Normal | **1.000** | **1.000** | **1.000** | **1.000** | 1.000 | 1.000 | 44 |
| 🔵 Pituitary | 0.977 | **1.000** | 0.991 | 0.988 | 0.998 | 0.992 | 84 |

**Confusion matrix** (test set, original scans; rows are the true class, columns the prediction)

<img src="images/v4/test_original_confusion_matrix.png" alt="Test-set confusion matrix in counts and row percentages">

Only **5 of 310** test scans are misclassified, all of them between tumor types: 1 glioma called meningioma,
2 meningiomas called glioma and 2 meningiomas called pituitary. **No tumor was predicted as normal and no normal
scan as a tumor.** The normal class, the one SMOTE balanced, is classified perfectly.

<details>
<summary><b>📉 ROC and precision-recall curves</b> (test set)</summary>
<br>

<img src="images/v4/test_original_roc_pr_curves.png" alt="One-vs-rest ROC curves and precision-recall curves for each class">

Every curve hugs the top-left (ROC) or top-right (precision-recall) corner: the model separates each class from
the rest at almost any threshold. The dashed diagonal is random guessing.

</details>

<details>
<summary><b>🧪 Validation-set confusion matrix</b></summary>
<br>

<img src="images/v4/val_original_confusion_matrix.png" alt="Validation-set confusion matrix">

</details>

<details>
<summary><b>📖 What each metric means</b></summary>
<br>

Think of one class at a time, for example *glioma*. Every scan is then a **true positive** (glioma, predicted
glioma), **false negative** (glioma, missed), **false positive** (not glioma, but predicted glioma) or **true
negative** (not glioma, correctly ruled out).

| Metric | Plain-language meaning | Test |
|:--|:--|:--:|
| **Accuracy** | Share of all scans classified correctly | 98.4% |
| **Precision** | When the model says "glioma", how often is it right? | 0.986 |
| **Recall (sensitivity)** | Of all real gliomas, how many did it find? The key number for not missing tumors | 0.986 |
| **Specificity** | Of all scans that are *not* glioma, how many did it correctly rule out? | 0.994 |
| **F1 score** | One number balancing precision and recall | 0.986 |
| **Balanced accuracy** | Average recall over the 4 classes; not inflated by the bigger classes | 98.6% |
| **Cohen's kappa** | Agreement with the true labels beyond lucky guessing (1 = perfect, 0 = chance) | 0.978 |
| **MCC** | Correlation between predictions and truth, using the whole confusion matrix (1 = perfect) | 0.978 |
| **ROC-AUC** | Chance the model ranks a random positive above a random negative, across all thresholds | 0.999 |
| **PR-AUC** | Precision-recall trade-off across thresholds; more telling than ROC-AUC for smaller classes | 0.997 |
| **Log loss** | How well the predicted *probabilities* match reality; lower is better | 0.123 |
| **Top-2 accuracy** | True class is among the model's two most likely guesses | 100% |

"Macro" means the metric is computed for each class and then averaged, so every class counts equally.
"Weighted" averages by class size.

</details>

### 🎯 Over- or underfitting?

| Rule | Comparison (accuracy, original scans) | Verdict |
|:--|:--|:--:|
| **Test vs validation** | test 98.39% vs validation 98.71%: difference −0.32 points, within ±1 | ✅ **Good fit** |
| Training vs validation | training 99.96% vs validation 98.71%: gap of 1.25 points | ✅ Small gap |

The project applies this rule: **test < validation → overfitted**, **test > validation → underfitted**, and a
difference within ±1 percentage point → **good fit**. On all images the result is the same (validation 98.29%,
test 98.94%, difference +0.65 points). The classic training-versus-validation gap is also small, so the model
generalizes to new scans instead of memorizing the training set.

---

## ⚖️ Handling class imbalance with SMOTE

The *normal* class has about half as many scans as each tumor class. Left alone, a CNN sees twice as many tumor
images per epoch and leans toward predicting tumors. **SMOTE** (Synthetic Minority Over-sampling Technique) fixes
this by creating new synthetic training scans for the smaller classes:

```mermaid
flowchart LR
    A["Real minority scan x"] --> B["Find its 5 nearest<br/>neighbours of the same class"] --> C["Pick a neighbour n<br/>and a random t in 0–1"] --> D["x_new = x + t·(n − x)"] --> E["Add x_new to the<br/>training set"]
    classDef s fill:#8957e522,stroke:#8957e5
    class A,B,C,D,E s
```

| Class | Training images before | After SMOTE | Synthetic added |
|:--|--:|--:|--:|
| Glioma | 5,047 | 5,110 | 63 |
| Meningioma | 5,110 | 5,110 | 0 |
| **Normal** | **2,450** | **5,110** | **2,660** |
| Pituitary | 4,725 | 5,110 | 385 |
| **Total** | **17,332** | **20,440** | **3,108** |

<img src="images/v4/smote_class_balance.png" alt="Training images per class before and after SMOTE">

<details>
<summary><b>What synthetic scans look like</b></summary>
<br>

<img src="images/v4/smote_synthetic_examples.png" alt="Six synthetic normal scans created by SMOTE">

Each one is a pixel-wise blend of two similar real normal scans.

</details>

Because SMOTE already balances the training set, **no class weights** are used in the loss (using both would
over-correct toward the minority class).

> [!TIP]
> Full notes on class imbalance, how SMOTE works, the rules for applying it, and how a CNN handles imbalanced
> classes: [**docs/class_imbalance_and_smote.md**](docs/class_imbalance_and_smote.md).

---

## ⚙️ How it works

The project is two files: [`brain_tumor_classifier.py`](brain_tumor_classifier.py), the program, and
[`test_brain_tumor_classifier.py`](test_brain_tumor_classifier.py), its unit tests. The program combines
object-oriented code and functions:

- **Functions** do one independent task each, such as preprocessing one image (`preprocess_mri_image()`),
  balancing the classes (`balance_with_smote()`) or computing the metrics (`compute_classification_metrics()`).
- **The `BrainTumorClassifier` class** runs the workflow. Each method is one step, and the data of each step
  is kept on the object for the next one. `run()` calls the steps in order, and `main()` creates the class and
  calls `run()`.

```mermaid
flowchart LR
    A["<b>load_dataset</b><br/>list images<br/>and scan IDs"] --> B["<b>split_dataset</b><br/>stratified 80/10/10<br/>by scan"] --> C["<b>preprocess_images</b><br/>OpenCV pipeline"] --> D["<b>balance_training_set</b><br/>SMOTE on<br/>training only"] --> E["<b>train_model</b><br/>EfficientNetB3<br/>fine-tuning"] --> F["<b>evaluate_model</b><br/>all metrics<br/>+ fit check"]
    classDef m fill:#1f6feb22,stroke:#1f6feb
    class A,B,C,D,E,F m
```

| Method | Functions it uses | What it does |
|:--|:--|:--|
| `load_dataset()` | `get_scan_id()`, `is_original_image()` | Lists every image with its class, and links each scan to its 6 augmented copies |
| `split_dataset()` | | Stratified 80 / 10 / 10 split by scan; stops with an error if any scan is in two sets |
| `preprocess_images()` | `preprocess_mri_image()`, `find_head_bounding_box()` | OpenCV pipeline for every image, one array per set |
| `balance_training_set()` | `balance_with_smote()`, `plot_class_balance()` | SMOTE on the training set only |
| `train_model()` | `build_cnn_model()`, `prepare_fine_tuning()`, `make_tf_dataset()` | EfficientNetB3 with a new 4-class output layer, two-phase training, early stopping on validation accuracy |
| `evaluate_model()` | `compute_classification_metrics()`, `compute_per_class_metrics()`, `diagnose_model_fit()` | Every metric on the training, validation and test sets, figures, and the over/underfitting check |

### Code quality

Every function and method follows the same standard:

| Practice | How it is applied |
|:--|:--|
| Naming and single responsibility | Each function does one task and is named for it with a verb, e.g. `balance_with_smote()`; every function stays within 40 lines of code, 5 parameters and a complexity of 10 |
| Type annotations | Every parameter and return value; checked with **mypy** (no issues) |
| Docstrings and comments | Google style with `Args`, `Returns`, `Raises` and `Examples`, plus comments explaining each block of code |
| Input validation | Every function checks its inputs before it starts |
| Error handling | Every function has its own `try/except` for the specific errors it can hit, logs the details and raises `BrainTumorClassifierError` with the original error attached |
| Logging | Python's `logging` module, to the console and to `outputs/brain_tumor_classifier.log`; every message names the function that wrote it |
| Constants | Every setting and threshold is a named constant at the top of the file |
| Unit tests | 57 **pytest** tests: normal cases, boundary cases and expected errors |
| Style | **Ruff** lint and formatting (PEP 8, PEP 257), settings in `pyproject.toml` |

```bash
pytest            # 57 passed
ruff check .      # All checks passed!
mypy *.py         # Success: no issues found
```

### The CNN and how it is trained

```mermaid
flowchart LR
    IN["MRI scan<br/>300×300 gray"] --> AUG["Random flip, rotation,<br/>zoom, contrast"] --> B3["EfficientNetB3<br/>pretrained on ImageNet"] --> GAP["Global average pooling<br/>+ dropout 0.4"] --> OUT["Softmax<br/>4 classes"]
    classDef pre fill:#8957e522,stroke:#8957e5
    classDef net fill:#2ea44f22,stroke:#2ea44f
    class IN,AUG pre
    class B3,GAP,OUT net
```

- **Phase 1:** backbone frozen, train only the new head (Adam, learning rate 1e-3, 5 epochs).
- **Phase 2:** unfreeze the backbone (BatchNorm layers stay frozen) and fine-tune everything with AdamW, a
  cosine-decaying learning rate from 1e-4 and label smoothing 0.1.
- **Early stopping** on validation accuracy (patience 8) keeps the best epoch: epoch 24 of 32, at 98.3% validation
  accuracy on all images. Training took 170 minutes on a Kaggle T4 GPU.

<img src="images/v4/training_curves.png" alt="Training and validation accuracy and loss over 32 epochs">

The dotted line marks the switch from phase 1 to phase 2: accuracy jumps from about 80% to 95% as soon as the
backbone is unfrozen, then validation accuracy climbs to about 98%. Loss stays above zero by design because of
label smoothing.

<details>
<summary><b>🛡️ Why split by scan? (avoiding data leakage)</b></summary>
<br>

The dataset stores every original scan together with **6 augmented copies**: brightened (`_BR_`), darkened (`_DA_`),
horizontally flipped (`_HF_`), rotated (`_RO_`), salt-and-pepper noise (`_SP_`) and vertically flipped (`_VF_`).

If the files are split at random, a flipped copy of a test scan can end up in the training set. The model then
scores well on test images it has effectively already seen. Many public notebooks for this dataset make this
mistake.

`get_scan_id()` gives every file a **scan ID** (`P_100_HF_.jpg` → `pituitary_tumor/P_100`) and splits the
**scan IDs**, so all 7 versions of a scan always land in the same split. The step fails if any scan appears in
two splits.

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

---

## 🔬 OpenCV preprocessing

Raw scans have a lot of empty background and come in different sizes (mostly 224×224 and 512×512). Some contain
salt-and-pepper noise, and brightness varies. Every image goes through this OpenCV pipeline before the CNN sees it:

<img src="images/opencv_steps.png" alt="OpenCV preprocessing steps for one scan per class">

<details>
<summary><b>Step-by-step breakdown</b></summary>
<br>

| # | Step | OpenCV | Why |
|:-:|:--|:--|:--|
| 1 | Read as grayscale | `cv2.imread(path, cv2.IMREAD_GRAYSCALE)` | MRI is single-channel |
| 2 | Remove noise | `cv2.medianBlur` | Removes salt-and-pepper dots while keeping edges sharp |
| 3 | Blur for masking | `cv2.GaussianBlur` | Smooths the image so the head outline comes out as one clean shape |
| 4 | Threshold | `cv2.threshold` | Pixels brighter than the background (measured from the image border) + 15 become the head mask |
| 5 | Clean the mask | `cv2.morphologyEx` (open, close) | *Open* removes specks; *close* fills gaps so the head is one solid blob |
| 6 | Find the head | `cv2.findContours` | The largest external contour is the head |
| 7 | Crop | `cv2.boundingRect` + slicing | Cuts away background so the head fills the frame |
| 8 | Boost contrast | `cv2.createCLAHE` | Local histogram equalization makes tumor boundaries stand out |
| 9 | Resize | `cv2.resize(..., interpolation=cv2.INTER_AREA)` | Every image becomes 300×300 |

The threshold adapts to each image's own background level, so brightened scans are still cropped correctly. If no
head outline is found, the full image is used instead of failing.

</details>

<details>
<summary><b>Raw vs. preprocessed samples</b></summary>
<br>

<img src="images/samples_raw_vs_opencv.png" alt="Raw scans next to their OpenCV-preprocessed versions">

</details>

---

## 🗂 Dataset

[**Brain MRI images dataset**](https://www.kaggle.com/datasets/babaraliuser/brain-mri-images-dataset) by Babar Ali on Kaggle.

| Class | Images | Original scans | Training | Validation | Test |
|:--|--:|--:|--:|--:|--:|
| Glioma tumor | 6,307 | 901 | 5,047 | 630 | 630 |
| Meningioma tumor | 6,391 | 913 | 5,110 | 637 | 644 |
| Normal | 3,066 | 438 | 2,450 | 308 | 308 |
| Pituitary tumor | 5,908 | 844 | 4,725 | 595 | 588 |
| **Total** | **21,672** | **3,096** | **17,332** | **2,170** | **2,170** |

The images are **not** included in this repository. Download them from Kaggle.

<details>
<summary><b>Class balance chart</b></summary>
<br>

<img src="images/class_balance.png" alt="Images and original scans per class">

</details>

---

## 🚀 Run it yourself

<details open>
<summary><b>Option 1: Your own machine</b></summary>
<br>

```bash
git clone https://github.com/vignxhhh/brain-tumor-mri-cnn.git
cd brain-tumor-mri-cnn
pip install -r requirements.txt

# download the dataset from Kaggle and unzip it (the four class folders are found automatically)
python brain_tumor_classifier.py    # run the whole workflow
pytest                              # run the unit tests
```

A GPU is strongly recommended: the full run takes about 3 hours on a T4. The SMOTE step works on the
full-resolution training images, so it needs plenty of RAM (a Kaggle GPU session's memory was enough).

</details>

<details>
<summary><b>Option 2: Kaggle (free GPU)</b></summary>
<br>

1. **Code → New Notebook**, then **File → Editor type → Script** (no notebook needed).
2. Paste in this launcher:
   ```python
   import subprocess

   subprocess.run(
       "cd /kaggle/working && pip install -q imbalanced-learn"
       " && git clone --depth 1 https://github.com/vignxhhh/brain-tumor-mri-cnn.git code"
       " && python code/brain_tumor_classifier.py",
       shell=True,
       check=True,
   )
   ```
3. **Add Input** → search *Brain MRI images dataset* (Babar Ali) → **+**.
4. **Settings → Accelerator → GPU T4**, and **Internet On**.
5. **Save Version → Save & Run All**. Results appear in the Output tab under `outputs/`.

</details>

<details>
<summary><b>Outputs</b></summary>
<br>

```
outputs/
├── brain_tumor_classifier.log        # log of the whole run, including any errors
├── split.csv                         # every image with its scan ID, class and split
├── efficientnetb3_smote_best.keras   # the trained model
├── figures/                          # confusion matrix, ROC curves, training curves, SMOTE charts
└── metrics/
    ├── metrics_original.csv          # every metric for training / validation / test (original scans)
    ├── metrics_all.csv               # same, all images
    ├── test_per_class.csv            # per-class metrics, test set, original scans
    ├── fit_diagnosis.json            # over/underfitting check
    ├── training_history.csv
    └── training_summary.json
```

The trained model (215 MB) is too large for GitHub; running the program produces it.

</details>

---

## 📈 How the model improved (v1 → v4)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/results_by_version_dark.png">
  <img src="images/results_by_version_light.png" alt="Accuracy on held-out test scans: v1 94.0%, tuned CNN 92.7%, EfficientNetB0 94.6%, v2.1 ensemble 94.8%, v3 EfficientNetB3 98.1%, v4 EfficientNetB3 + SMOTE 98.4%">
</picture>

| Version | What changed | Test accuracy | Macro F1 | MCC |
|:--|:--|:--:|:--:|:--:|
| v1 | Hand-designed CNN (4 conv blocks, 1.2M parameters), 224px, class weights | 94.0% | 0.944 | 0.918 |
| v2 | CNN architecture and hyperparameters searched with **Keras Tuner** (30 configurations) | 92.7% | 0.929 | 0.901 |
| v2 | Transfer learning: **EfficientNetB0**, 224px | 94.6% | 0.949 | 0.927 |
| v2.1 | Ensemble + test-time augmentation of the v1 / v2 models | 94.8% | 0.951 | 0.930 |
| v3 | **EfficientNetB3 at 300px**, cosine learning-rate schedule, label smoothing | 98.1% | 0.982 | 0.974 |
| **v4** | **Python scripts, stratified 80/10/10 split, SMOTE on the training set** | **98.4%** | **0.986** | **0.978** |

v1 to v3 used a 70 / 15 / 15 split (465 original test scans) with class weights for imbalance; v4 uses the
80 / 10 / 10 split with SMOTE (310 original test scans), so its test set is different. v1 to v3 were built as
Jupyter notebooks; they are kept in the repository history at
[commit `fade641`](https://github.com/vignxhhh/brain-tumor-mri-cnn/tree/fade641).

<details>
<summary><b>🔧 Hyperparameter optimization with Keras Tuner (v2)</b></summary>
<br>

Keras Tuner's **Hyperband** algorithm trained **30 CNN configurations** (about 2 hours on a T4 GPU), keeping the
best by validation accuracy. It starts many configurations with a small training budget, keeps the best third,
gives those more epochs, and repeats.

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

The ten best configurations ranged from 91.8% down to 81.7% validation accuracy, so architecture and
hyperparameters made a 10-point difference. The tuned CNN still did not beat a pretrained EfficientNet, which led
to transfer learning in v3 and v4.

</details>

---

## 📁 Repository structure

```
brain-tumor-mri-cnn/
├── brain_tumor_classifier.py       # the program: BrainTumorClassifier class + functions
├── test_brain_tumor_classifier.py  # 57 pytest unit tests
├── pyproject.toml                  # Ruff, mypy and pytest settings
├── docs/
│   └── class_imbalance_and_smote.md
├── images/                         # figures used in this README
├── requirements.txt
└── README.md
```

---

## ⚠️ Limitations

> [!WARNING]
> This is a student learning project and **not a medical device**. It must not be used to diagnose anyone.

- Results come from **one dataset**. Scans from other hospitals, MRI machines or imaging protocols may score lower.
- The test set has 310 original scans, so each scan is worth about 0.3 percentage points of accuracy.
- SMOTE blends images pixel by pixel; synthetic scans are not always anatomically realistic, which is why they are
  used only for training and never for evaluation.
- **Meningioma** has the lowest recall (95.7%); its errors are confusions with glioma and pituitary tumors.
- Each prediction looks at a single 2D slice, not a full 3D MRI volume.

---

## ✅ Conclusion

This project set out to classify brain MRI scans into glioma, meningioma, pituitary tumor and normal with a CNN,
following the complete machine learning workflow. The final pipeline, written entirely as Python scripts, reaches
**98.4% accuracy, 0.986 macro F1 and 0.978 MCC on 310 held-out test scans**.

Key findings:

- **Transfer learning was the biggest gain.** A pretrained EfficientNetB3 at 300×300 outperformed both a
  hand-designed CNN (94.0%) and a CNN optimized with Keras Tuner (92.7%).
- **SMOTE solved the class imbalance.** After SMOTE raised the normal class from 2,450 to 5,110 training images,
  normal scans were classified perfectly (100% precision and recall), and no tumor was ever mistaken for a normal
  scan, the most costly error in a medical setting.
- **The model generalizes.** Validation (98.7%) and test (98.4%) accuracy agree within one point, so by the
  test-versus-validation rule the model is a good fit, neither overfitted nor underfitted.
- **A careful split matters as much as the model.** Splitting by scan and applying SMOTE only after the split, to
  the training set only, keeps every reported number free of data leakage.

The remaining errors are between tumor types, mainly meningioma confused with glioma or pituitary tumors. Future
work could test the model on MRI data from other sources, use 3D MRI volumes instead of single slices, compare
SMOTE with class weights and focal loss in a controlled experiment, and add explainability methods such as
Grad-CAM to show which regions of a scan drive each prediction.

---

<div align="center">

**Built by [Vigneshwar](https://github.com/vignxhhh)** · Computer Engineering, Arizona State University

If this project was useful or interesting, consider giving it a ⭐

</div>
