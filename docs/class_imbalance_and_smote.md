# Class imbalance, SMOTE, and how a CNN deals with imbalanced classes

Learning notes for the v4 pipeline (`brain_tumor_classifier.py`). They cover what class imbalance is, the ways to handle it, how SMOTE
works and the rules for applying it, and what a CNN does (and does not do) about imbalance on its own.

---

## 1. What is an imbalanced classification problem?

A dataset is **imbalanced** when some classes have many more examples than others. This one is mildly
imbalanced. Training split, after the stratified 80/10/10 split:

| Class | Training images | Share |
|:--|--:|--:|
| Glioma | 5,047 | 29.1% |
| Meningioma | 5,110 | 29.5% |
| **Normal** | **2,450** | **14.1%** |
| Pituitary | 4,725 | 27.3% |

The *normal* class (the minority class) has about half as many images as each tumor class.

**Why it matters:**

- **The model is pulled toward the big classes.** Training minimizes the average loss over all images. With twice
  as many tumor images, mistakes on tumors cost more in total than mistakes on normal scans, so the model gets more
  practice on, and leans toward, the majority classes.
- **Accuracy can hide it.** In a dataset with 95% of class A, a model that always says "A" is 95% accurate and
  useless. Metrics that treat every class equally show the problem instead: balanced accuracy, macro precision,
  recall and F1, MCC, Cohen's kappa and PR-AUC. That is why the project reports all of them.

---

## 2. Ways to handle imbalance

| Level | Technique | Idea |
|:--|:--|:--|
| **Data** | Random oversampling | Repeat minority images until the classes are equal. Simple, but exact copies can lead to overfitting. |
| | Random undersampling | Throw away majority images. Balances the classes but wastes data. |
| | **SMOTE** | Create *new*, synthetic minority examples between existing ones (used in v4). |
| | Data augmentation | New versions of real images (flips, rotations, brightness). This dataset already ships 6 augmented copies of every scan. |
| **Algorithm** | Class weights | Make each minority example count more in the loss (used in v1 to v3). |
| | Focal loss | Down-weight easy examples so the model focuses on the hard ones. |
| **Evaluation** | Imbalance-aware metrics | Balanced accuracy, macro F1, MCC, kappa, PR-AUC, per-class recall. |
| | Stratified splitting | Keep the same class proportions in training, validation and test. |

---

## 3. SMOTE: Synthetic Minority Over-sampling Technique

SMOTE (Chawla et al., 2002) creates synthetic examples of the minority class instead of copying existing ones.

**The algorithm,** for every synthetic sample:

1. Pick a real minority-class example **x**.
2. Find its **k nearest neighbours** within the same class (k = 5 by default).
3. Pick one of those neighbours, **n**, at random.
4. Pick a random number **t** between 0 and 1.
5. Create the new example on the straight line between them:

   **x_new = x + t × (n − x)**

It repeats this until the minority class is as large as the majority class.

```mermaid
flowchart LR
    A["Real minority image x"] --> B["Find its 5 nearest<br/>neighbours of the same class"]
    B --> C["Pick one neighbour n<br/>and a random t in 0-1"]
    C --> D["x_new = x + t·(n − x)"]
    D --> E["Add x_new to the<br/>training set"]
```

**For images,** each 300×300 grayscale scan is flattened into a vector of 90,000 pixel values, and SMOTE
interpolates between two scans pixel by pixel. A synthetic scan is a blend of two real scans of the same class.

**In this project** (`balance_with_smote()`, with `imblearn.over_sampling.SMOTE`):

| Class | Before SMOTE | After SMOTE | Synthetic images added |
|:--|--:|--:|--:|
| Glioma | 5,047 | 5,110 | 63 |
| Meningioma | 5,110 | 5,110 | 0 |
| Normal | 2,450 | 5,110 | 2,660 |
| Pituitary | 4,725 | 5,110 | 385 |
| **Total** | **17,332** | **20,440** | **3,108** |

---

## 4. The rules for applying SMOTE correctly

```mermaid
flowchart TB
    D["Original dataset"] --> S["Stratified split by scan"]
    S --> TR["Training 80%"]
    S --> VA["Validation 10%"]
    S --> TE["Test 10%"]
    TR --> SM["Apply SMOTE"] --> M["Model training"]
    VA -. "no SMOTE" .-> V["Validation and final testing"]
    TE -. "no SMOTE" .-> V
    M --> P["Performance evaluation"]
    V --> P
```

1. **Never apply SMOTE before splitting.** If SMOTE runs on the whole dataset, a synthetic training image can be a
   blend of a test image. The model then has partly seen the test set, and the test score is inflated.
2. **Apply SMOTE to the training set only.** Validation and test sets must stay real, untouched data, because
   they stand in for new patients. Synthetic scans there would measure performance on data that does not exist.
3. **Split by scan, not by image.** Every scan here also has 6 augmented copies. All seven images of a scan stay in
   the same split, so no copy of a test scan is in training. (`split_dataset()` checks this.)

`BrainTumorClassifier.run()` runs the steps in exactly this order: split → preprocess → SMOTE (training only) → train → evaluate.

**Limitations of SMOTE on images:** pixel-wise blending of two scans can produce slightly "ghosted" images that are
not anatomically real, and it ignores the spatial structure that a CNN relies on. It works well when the two scans
are similar (nearest neighbours usually are), which is why SMOTE picks neighbours rather than random pairs.

---

## 5. How does a CNN handle imbalanced classes?

**On its own, it doesn't.** A CNN learns by minimizing the average loss over its training images. Nothing in the
convolution layers knows that one class is rarer. Imbalance shows up in three ways:

- **More gradient updates from the majority classes.** Each epoch has twice as many tumor images as normal ones,
  so the weights are shaped mostly by tumor examples.
- **A biased output layer.** The final softmax layer's bias terms learn the class frequencies (the "prior"). With
  an uncertain image, the CNN leans toward the more common classes.
- **Weaker features for the minority class.** Fewer examples means fewer chances to learn what makes that class
  distinctive.

**What makes a CNN handle imbalance well is what we do around it:**

| Method | Where it acts | Used in this project |
|:--|:--|:--|
| SMOTE / oversampling | Balances the training data before the CNN sees it | **v4** |
| Class weights in the loss | Each minority example counts more | v1 to v3 |
| Data augmentation | More varied examples of every class | All versions (dataset copies + random flips, rotation, zoom, contrast) |
| Transfer learning | Pretrained ImageNet features need fewer examples per class | v2 to v4 (EfficientNet) |
| Label smoothing | Keeps the model from becoming over-confident | v3, v4 |
| Imbalance-aware metrics | Shows whether the minority class is actually learned | All versions |

In v4, SMOTE already balances the training set, so class weights are switched off. Using both would
over-correct toward the minority class.

---

## 6. Over- and underfitting check used in this project

After training, `diagnose_model_fit()` compares the scores on the three splits:

- **test score < validation score** → the model is **overfitted** (it fits the data it was tuned on better than new data)
- **test score > validation score** → the model is **underfitted**
- within ±1% → **good fit**

It also reports the training-versus-validation gap. A large gap there (training much higher than validation) is
the classic sign of overfitting during training.
