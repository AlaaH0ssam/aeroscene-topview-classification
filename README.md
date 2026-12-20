
# 🛰️ AeroScene: Top-View Scene Classification with CNNs, ViT and Ensembles
 
> **Team T72 · Neural Networks Course · Faculty of Computer and Information Sciences, Ain Shams University**
> FCIS 2026 Kaggle competition: classifying aerial (top-view) images into 11 scene categories.
 
![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)
![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Public%2098.91%25-20beff?logo=kaggle)
![Colab](https://img.shields.io/badge/Run%20on-Google%20Colab-f9ab00?logo=googlecolab)
 
---
 
## 📌 Overview
 
We trained and compared **seven deep-learning approaches** on aerial scene classification. Most were built **from scratch** (VGG, ResNet, DenseNet, MobileNetV1, Vision Transformer), and one used **transfer learning** (EfficientNet-B0). We then combined the strongest models with **weighted soft-voting ensembles**.
 
| 🏆 Result | Configuration | Score |
|---|---|---|
| **Best public Kaggle score** | EfficientNet + ResNet (50/50) | **98.91%** |
| **Best validation accuracy** | EfficientNet + ResNet + DenseNet (40/40/20) | **98.69%** |
| Best single model (validation, with TTA) | EfficientNet-B0 / VGG-style CNN | 97.95% |
 
---
 
## 🗂️ Dataset
 
| Item | Value |
|---|---|
| Labeled images | 11,476 (RGB, 256 × 256) |
| Train / validation split | 9,180 / 2,296 (stratified 80/20, seed 42) |
| Test images | 1,100 |
| Classes | 11, roughly balanced |
 
**Classes:** `baseball_field` · `beach` · `dense_residential` · `farmland` · `forest` · `harbor` · `medium_residential` · `parking_lot` · `river` · `sparse_residential` · `storage_tanks`
 
Expected data layout (unzipped from `competation data.zip`):
 
```
Data/
├── data/                  # training images (<image_id>.jpg)
├── test/                  # test images
├── labels.csv             # image_id, label
├── test.csv               # image_id
└── sample_submission.csv  # image_id, label
``` 
---
 
## 🧠 Models
 
### 1. VGG-style CNN (from scratch, Keras)
Five convolutional blocks (32, 64, 128, 256, 256 filters), each with two 3×3 convolutions → BatchNorm → ReLU → MaxPool, followed by Global Average Pooling, dropout and a dense head. We built it up **one change per trial**:
 
| # | Change | Params | Val. acc | 8-view TTA |
|---|---|---|---|---|
| 1 | Basic VGG (no BN, Flatten) | 6.55M | 93.86% | 95.51% |
| 2 | + BatchNorm, GAP replaces Flatten | 2.43M | 97.60% | – |
| 3 | + Dropout 0.4 / 0.3 ✅ **selected** | 2.43M | **97.69%** | **97.95%** |
| 4 | + 3rd conv in blocks 4 & 5 | 3.61M | 97.13% | 97.34% |
 
### 2. ResNet-style CNN (from scratch, Keras)
3×3 stem (32 filters), then four residual stages (2, 3, 3, 2 blocks; 64→512 filters) with projection shortcuts, GAP, Dropout 0.4. **12.6M params**: **97.74%** val (97.82% with TTA).
 
### 3. DenseNet-style CNN (from scratch, Keras)
Four dense blocks (4, 6, 8, 6 layers), growth rate k = 32, transition layers with compression 0.5. **1.74M params**: **96.52%** val.
 
### 4. EfficientNet-B0 (transfer learning, PyTorch)
ImageNet-pretrained, with the classifier replaced by `Linear(1280 → 11)`.
 
| Stage | Settings | Val. acc |
|---|---|---|
| Head training | Frozen backbone, Adam LR 1e-3, 5 epochs | 95.86% |
| Fine-tuning | Last two feature modules unfrozen, LR 1e-4, 10 epochs | 97.74% |
| + TTA | 4 rotations × flip | **97.95%** |
 
We also ran a **learning-rate finder** (1e-6 → 1e-2) to check that the conservative fine-tuning LR was a safe choice.
 
### 5. MobileNetV1 (from scratch, PyTorch)
Depthwise-separable blocks, width multiplier 1.0. **3.2M params**: **95.08%** val.
 
### 6. Vision Transformer (from scratch, PyTorch)
16×16 patches, class token, positional embeddings, multi-head self-attention, all implemented by hand.
 
| Trial | Main changes | Val. acc |
|---|---|---|
| V1 | 256-d, 8 heads, 6 blocks | 84.84% |
| V2 | Dropout, rotation/color jitter, label smoothing, cosine LR | 88.11% |
| V3 | 384-d, 8 blocks, Mixup, warm-up + cosine | 88.94% |
| V4 | 10 blocks, DropPath, Mixup/CutMix | 89.33% |
 
> Without pretraining, the ViT stayed well behind the CNNs on a dataset of this size, so we left it out of the ensemble.
 
---
 
## ⚙️ Shared Training Setup (Keras models)
 
| Setting | Value |
|---|---|
| Input / batch | 256 × 256 RGB / 16 |
| Augmentation | Random 90° rotations, flips, brightness (training only) |
| Optimizer | AdamW (LR 1e-3, weight decay 1e-4) |
| Loss | Categorical cross-entropy, label smoothing 0.1 |
| Callbacks | Best-val checkpoint, EarlyStopping (5), ReduceLROnPlateau (×0.5, patience 4) |
| TTA | 8 views: 4 rotations × horizontal flip, averaged probabilities |
 
---
 
## 🤝 Ensemble (Weighted Soft Voting)
 
$$P_{ensemble} = w_E P_E + w_V P_V + w_R P_R + w_D P_D,\quad \sum w = 1$$
 
The predicted class is `argmax(P_ensemble)`. Before combining, the code checks that image IDs and class columns match across all probability files.
 
| EfficientNet | VGG | ResNet | DenseNet | Val. acc | Kaggle public |
|---|---|---|---|---|---|
| 0.50 | – | 0.50 | – | 98.56% | **98.91%** 🥇 |
| 0.50 | 0.25 | 0.25 | – | 98.52% | – |
| 0.40 | – | 0.40 | 0.20 | **98.69%** | 98.36% |
| 1/3 | 1/3 | 1/3 | – | 98.43% | – |
 
**Takeaways**
- Combining two strong, *different* models (EfficientNet + ResNet) beat averaging every available model.
- The highest validation score did **not** give the highest public score. The weights were tuned on validation, so small validation gains don't always carry over to the test set.
 
---
 
## 📁 Repository Structure
 
```
├── notebooks/
│   ├── NN_T72_merged.ipynb      # VGG, ResNet, DenseNet, EfficientNet-B0, ensemble
│   └── ViT_from_scratch.ipynb   # Vision Transformer trials (V1–V4)
├── report/
│   └── T72_NN_Report.pdf        # Full experiments report   
├── submissions/                 # Kaggle submission CSVs
│   ├── submission_eff_resnet.csv
│   └── submission_eff_res_dense.csv
├── requirements.txt
└── README.md
```
 
---
 
## 🚀 How to Run
 
1. Open the notebooks in **Google Colab** (GPU runtime recommended).
2. Upload `competation data.zip` to your Google Drive at `MyDrive/`.
3. Run the cells in order. Each notebook mounts Drive, extracts the data, trains, and saves:
   - model checkpoints → `MyDrive/saved_models/`
   - validation/test probabilities → `MyDrive/ensemble_outputs/`
4. Run the **Ensemble** section to combine the probabilities and produce the submission CSVs.
 
**Main dependencies**
 
```
tensorflow
torch
torchvision
scikit-learn
pandas
numpy
matplotlib
seaborn
pillow
```
 
---
 
## 📄 Report
 
The full write-up, with training curves, confusion matrices and analysis for every trial, is in [`report/T72_NN_Report.pdf`](report/T72_NN_Report.pdf).
 
---
 
## 👥 Team T72
 
| Name | Contribution |
|---|---|
| Gehad Ibrahim | VGG-style CNN |
| Alaa HossamEldeen | ResNet-style CNN |
| Tasneem Osama | DenseNet-style CNN |
| Basmala Ahmed | EfficientNet-B0 |
| Muhamed Moafaq | Vision Transformer (ViT) |

Faculty of Computer and Information Sciences, Ain Shams University, Cairo, Egypt.
 
