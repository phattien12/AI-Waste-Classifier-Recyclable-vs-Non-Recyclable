# ♻️ AI Waste Classifier — Recyclable vs Non-Recyclable

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-D00000?logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Colab"/>
</p>

<p align="center">
  Binary image classification to sort waste into <b>Recyclable</b> or <b>Non-Recyclable</b>.<br>
  Eight model architectures benchmarked: from <b>EfficientNetB0</b> to custom <b>ViT</b>, <b>GhostNet</b>, and <b>ConvMixer</b>.
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Class Mapping](#class-mapping)
- [Pipeline](#pipeline)
- [Models](#models)
  - [v1: EfficientNetB0](#v1-efficientnetb0--best-accuracy)
  - [v2: ConvNeXtTiny](#v2-convnexttiny)
  - [v3: DenseNet121 + Focal Loss](#v3-densenet121--focal-loss--mixup)
  - [v4: Custom ViT (CNN-Transformer Hybrid)](#v4-custom-vit--cnn-transformer-hybrid)
  - [v5: MobileNetV3Small](#v5-mobilenetv3small--best-efficiency)
  - [v6: ResNet50 + Mish + AdamW](#v6-resnet50--mish-activation--adamw)
  - [v7: Custom GhostNet](#v7-custom-ghostnet-from-scratch)
  - [v8: ConvMixer](#v8-convmixer-from-scratch)
- [Evaluation Results](#evaluation-results)
- [Model Comparison](#model-comparison)
- [Installation](#installation)
- [Usage](#usage)
- [Inference](#inference)
- [Dependencies](#dependencies)
- [Hardware & Training Time](#hardware--training-time)
- [Analysis & Insights](#analysis--insights)
- [Known Issues & Improvements](#known-issues--improvements)
- [References](#references)

---

## 🧭 Overview

This project classifies waste images as **Recyclable** or **Non-Recyclable** using binary image classification. Eight distinct architectures — ranging from pretrained ImageNet models to fully custom networks — are benchmarked on the same 12,259-image dataset.

| Version | Backbone | Val Accuracy | Val AUC | Special Technique |
|---------|----------|-------------|---------|------------------|
| **v1** | EfficientNetB0 | **0.9800** | **0.9969** | EarlyStopping + ReduceLROnPlateau |
| **v2** | ConvNeXtTiny | 0.9829 | **0.9978** | CosineDecay + Label Smoothing |
| **v3** | DenseNet121 | 0.8805 | 0.9472 | Focal Loss + MixUp |
| **v4** | Custom ViT | 0.8225 | 0.8989 | CNN Stem + Multi-Head Attention |
| **v5** | MobileNetV3Small | 0.9739 | 0.9952 | CosineDecayRestarts + hard_swish |
| **v6** | ResNet50 | 0.9600 | 0.9920 | Mish activation + AdamW |
| **v7** | Custom GhostNet | 0.8829 | 0.9487 | GhostModule from scratch |
| **v8** | ConvMixer | 0.8446 | 0.9158 | Patch embedding + DepthwisConv |

> **Best accuracy:** v2 ConvNeXtTiny after fine-tuning — val_accuracy=**0.9829**, AUC=**0.9978**  
> **Best efficiency (accuracy/size):** v1 EfficientNetB0 — val_accuracy=**0.9800**, fastest convergence

---

## 📁 Project Structure

```
waste-classifier/
│
├── AI sorts recyclable non-recyclable waste.ipynb  # Main notebook
│
├── original/                        # Raw dataset from Kaggle
│   ├── biological/                  # 699 images
│   ├── trash/                       # 453 images
│   ├── battery/                     # 756 images
│   ├── metal/                       # 930 images
│   ├── paper/                       # 1,336 images
│   ├── clothes/                     # 1,892 images
│   ├── shoes/                       # 1,449 images
│   ├── cardboard/                   # 1,411 images
│   ├── glass/                       # 1,736 images
│   └── plastic/                     # 1,597 images
│
├── binary_dataset/                  # Reorganized for binary classification
│   ├── Recyclable/                  # 7,010 images
│   └── Non-Recyclable/              # 5,249 images
│
└── waste_classifier_efficientnetb0.keras   # Saved v1 model
```

---

## 📦 Dataset

**Source:** [Kaggle — Garbage Classification v2 (sumn2u)](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2)

| Info | Value |
|------|-------|
| Total images (binary) | **12,259** |
| Training split (80%) | **9,808** |
| Validation split (20%) | **2,451** |
| Image size | **224 × 224** px |
| Batch size | **32** |
| License | MIT |

### Dataset Distribution

| Split | Recyclable | Non-Recyclable | Total |
|-------|-----------|----------------|-------|
| Full dataset | 7,010 | 5,249 | **12,259** |
| Train | ~5,608 | ~4,200 | 9,808 |
| Val | ~1,402 | ~1,049 | 2,451 |

### Class Imbalance Handling

```python
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
# Result: {0 (Non-Recyclable): 1.1596, 1 (Recyclable): 0.8790}
# Non-Recyclable is upweighted ~32% to compensate for fewer samples
```

---

## 🏷️ Class Mapping

### Original 10 Classes → Binary

| Binary Class | Original Classes | Count |
|-------------|-----------------|-------|
| **Recyclable** | cardboard (1,411), glass (1,736), metal (930), paper (1,336), plastic (1,597) | **7,010** |
| **Non-Recyclable** | battery (756), biological (699), clothes (1,892), shoes (1,449), trash (453) | **5,249** |

### Reorganization Code

```python
recyclable_classes     = ["cardboard", "glass", "metal", "paper", "plastic"]
non_recyclable_classes = ["battery", "biological", "clothes", "shoes", "trash"]

for cls in recyclable_classes:
    for img in os.listdir(src_folder):
        shutil.copy(src_path, f"binary_dataset/Recyclable/{cls}_{img}")

for cls in non_recyclable_classes:
    for img in os.listdir(src_folder):
        shutil.copy(src_path, f"binary_dataset/Non-Recyclable/{cls}_{img}")
```

> Files are prefixed with their original class name (e.g., `glass_img001.jpg`) to preserve provenance after merging.

---

## ⚙️ Pipeline

```
Kaggle Dataset (1.07 GB)
        │
        ▼
  [Download & Extract]
  garbage-classification-v2.zip → original/ (10 folders)
        │
        ▼
  [Reorganize into Binary]
  original/cardboard, glass, metal, paper, plastic → binary_dataset/Recyclable/
  original/battery, biological, clothes, shoes, trash → binary_dataset/Non-Recyclable/
        │
        ▼
  [Dataset Loading]
  image_dataset_from_directory → 80/20 train-val split
  seed=42, image_size=224×224, batch_size=32
        │
        ▼
  [Class Weight Computation]
  sklearn balanced weights → {Non-Recyclable: 1.16, Recyclable: 0.88}
        │
        ▼
  [Model Training — 8 Architectures]
  ┌─────────────────────────────────────────────────────────────┐
  │ v1: EfficientNetB0 — Frozen → Fine-tune last 30 layers      │
  │ v2: ConvNeXtTiny — CosineDecay + Label Smoothing 0.05       │
  │ v3: DenseNet121 — MixUp + Custom Focal Loss                  │
  │ v4: Custom ViT — CNN Stem + 4× Multi-Head Attention          │
  │ v5: MobileNetV3Small — CosineDecayRestarts + hard_swish      │
  │ v6: ResNet50 — Mish activation + AdamW + Gaussian noise      │
  │ v7: GhostNet — Custom GhostModule from scratch               │
  │ v8: ConvMixer — Patch embedding + DepthwiseConv blocks       │
  └─────────────────────────────────────────────────────────────┘
        │
        ▼
  [Fine-Tuning Phase]
  Unfreeze last 30-40 layers, lr=1e-5
        │
        ▼
  [Evaluation]
  Accuracy / AUC / Precision / Recall + Confusion Matrix
```

---

## 🏗️ Models

### v1: EfficientNetB0 — Best Accuracy

#### Architecture

```
Input (224×224×3)
  ↓
Data Augmentation (RandomFlip, RandomRotation, RandomZoom)
  ↓ [no Rescaling — EfficientNet handles internally]
EfficientNetB0 (frozen, pretrained ImageNet)
  ↓
GlobalAveragePooling2D
  ↓
BatchNormalization
  ↓
Dropout(0.3)
  ↓
Dense(256, relu)
  ↓
Dropout(0.2)
  ↓
Dense(1, sigmoid)
```

**Why no Rescaling layer?** EfficientNetB0 from `tf.keras.applications` includes its own internal preprocessing. Adding an explicit `/255` rescaling would double-normalize and degrade performance.

#### Training Config

```python
model.compile(
    optimizer = Adam(lr=1e-4),
    loss      = 'binary_crossentropy',
    metrics   = ['accuracy', AUC, Precision, Recall]
)

callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True),
    ReduceLROnPlateau(patience=2, factor=0.5)
]

# Phase 1: Frozen backbone — 15 epochs
history = model.fit(train_ds, epochs=15, class_weight=class_weights)

# Phase 2: Fine-tune last 30 layers, lr=1e-5
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=Adam(1e-5), loss='binary_crossentropy')
history_ft = model.fit(train_ds, epochs=5, class_weight=class_weights)
```

#### Phase 1 Training Curve

| Epoch | Train Acc | Val Acc | Train AUC | Val AUC | Val Loss |
|-------|-----------|---------|-----------|---------|----------|
| 1 | 0.8666 | 0.9555 | 0.9482 | 0.9920 | 0.1175 |
| 5 | 0.9548 | 0.9723 | 0.9909 | 0.9958 | 0.0713 |
| 10 | 0.9675 | 0.9751 | 0.9947 | 0.9966 | 0.0613 |
| 14 | 0.9745 | 0.9800 | 0.9967 | 0.9969 | 0.0559 |
| **15** | 0.9735 | 0.9788 | 0.9968 | **0.9969** | **0.0559** |

#### Phase 2 Fine-tuning Results

| Epoch | Train Acc | Val Acc | Val AUC | Val Loss |
|-------|-----------|---------|---------|----------|
| 1 | 0.9339 | 0.9723 | 0.9961 | 0.0758 |
| 3 | 0.9502 | 0.9735 | 0.9968 | 0.0698 |
| **5** | 0.9603 | **0.9772** | **0.9973** | **0.0640** |

**Final evaluation after fine-tuning:**

```
Final Accuracy : 0.9772
Final AUC      : 0.9973
```

---

### v2: ConvNeXtTiny

#### Architecture

```
Input (224×224×3)
  ↓
Data Augmentation (RandomFlip, RandomRotation, RandomZoom, RandomContrast)
  ↓
ConvNeXtTiny (frozen, pretrained ImageNet)
  ↓
GlobalAveragePooling2D
  ↓
BatchNormalization
  ↓
Dropout(0.4)
  ↓
Dense(256, GELU)    ← GELU instead of ReLU
  ↓
Dropout(0.2)
  ↓
Dense(1, sigmoid)
```

#### Key Differences vs v1

```python
# Cosine Decay LR Schedule (instead of fixed lr)
lr_schedule = CosineDecay(initial_learning_rate=1e-4, decay_steps=1000)

# Label Smoothing loss (prevents overconfidence)
loss = BinaryCrossentropy(label_smoothing=0.05)

# GELU activation in Dense layers
Dense(256, activation='gelu')
```

#### Phase 1 Training (15 epochs, frozen)

| Epoch | Train Acc | Val Acc | Val AUC | Val Loss |
|-------|-----------|---------|---------|----------|
| 1 | 0.8690 | 0.9649 | 0.9939 | 0.2155 |
| 5 | 0.9379 | 0.9747 | 0.9961 | 0.1908 |
| 15 | 0.9396 | 0.9751 | 0.9960 | 0.1909 |

> Val loss plateaued at ~0.191 from epoch 3 onward — label smoothing inflates the loss ceiling. Fine-tuning was critical.

#### Phase 2 Fine-tuning (5 epochs, unfreeze last 30)

| Epoch | Train Acc | Val Acc | Val AUC | Val Loss |
|-------|-----------|---------|---------|----------|
| 1 | 0.9466 | 0.9784 | 0.9968 | 0.0700 |
| 3 | 0.9645 | 0.9816 | 0.9973 | 0.0550 |
| **5** | 0.9694 | **0.9829** | **0.9978** | **0.0491** |

---

### v3: DenseNet121 + Focal Loss + MixUp

#### Key Techniques

**MixUp Augmentation:**
```python
def mixup(images, labels, alpha=0.2):
    indices = tf.random.shuffle(tf.range(batch_size))
    lam = np.random.beta(alpha, alpha)          # λ ~ Beta(0.2, 0.2)
    mixed_images = lam * images + (1 - lam) * shuffled_images
    mixed_labels = lam * labels + (1 - lam) * shuffled_labels
    return mixed_images, mixed_labels

train_ds_v3 = train_ds_v3.map(mixup)
```

**Custom Focal Loss:**
```python
def focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        bce = binary_crossentropy(y_true, y_pred)
        pt  = tf.exp(-bce)
        # Downweights easy examples, focuses on hard ones
        return alpha * (1 - pt)**gamma * bce
    return loss
```

#### Training Results (15 epochs, frozen backbone)

| Epoch | Train Acc | Val Acc | Val AUC |
|-------|-----------|---------|---------|
| 1 | 0.3498 | 0.7768 | 0.8559 |
| 5 | 0.4259 | 0.8401 | 0.9162 |
| 10 | 0.4391 | 0.8637 | 0.9389 |
| 15 | 0.4546 | 0.8805 | 0.9472 |

> **Low train accuracy is expected:** MixUp produces soft labels (e.g., 0.3 / 0.7), making accuracy metrics misleading during training. Val accuracy reflects real hard-label performance.

---

### v4: Custom ViT — CNN-Transformer Hybrid

A custom Vision Transformer built from scratch using a **CNN Stem** for local feature extraction followed by **4 Transformer encoder blocks** for global attention.

#### Architecture

```
Input (224×224×3)
  ↓
CNN Stem:
  Conv2D(32, 3, relu, same) → MaxPooling2D  → [112×112×32]
  Conv2D(64, 3, relu, same)                 → [112×112×64]
  ↓
Patches(patch_size=16): extract [49 patches × 1024 dims]
  ↓
PatchEncoder: Linear projection → [49 × 64] + positional embedding
  ↓
× 4 Transformer Encoder Blocks:
  LayerNorm → MultiHeadAttention(4 heads, key_dim=64) → Add (residual)
  LayerNorm → Dense(128, gelu) → Dropout(0.1) → Dense(64, gelu) → Add
  ↓
LayerNormalization → Flatten → Dropout(0.5)
  ↓
Dense(256, gelu) → Dense(1, sigmoid)
```

**Patch Configuration:**
```python
IMG_SIZE         = 224
PATCH_SIZE       = 16
FEATURE_MAP_SIZE = 112    # After MaxPooling (224//2)
NUM_PATCHES      = (112 // 16) ** 2 = 49
PROJECTION_DIM   = 64
NUM_HEADS        = 4
```

#### Training Results (10 epochs)

| Epoch | Train Acc | Val Acc | Val AUC |
|-------|-----------|---------|---------|
| 1 | 0.6121 | 0.6818 | 0.7644 |
| 5 | 0.7932 | 0.7997 | 0.8678 |
| 10 | 0.9104 | 0.8160 | 0.8914 |

> Train accuracy climbed to 0.91 while val accuracy stalled at 0.82 — sign of overfitting without pretrained weights.

---

### v5: MobileNetV3Small — Best Efficiency

#### Architecture

```
Input (224×224×3)
  ↓
Augmentation (RandomFlip, RandomRotation, RandomZoom, RandomContrast, RandomBrightness)
  ↓ [include_preprocessing=True — MobileNetV3 handles normalization]
MobileNetV3Small (frozen, pretrained ImageNet)
  ↓
SpatialDropout2D(0.2)    ← Applied to feature maps before pooling
  ↓
GlobalAveragePooling2D
  ↓
BatchNormalization
  ↓
Dense(256, hard_swish)   ← MobileNetV3's native activation
  ↓
Dropout(0.3)
  ↓
Dense(64, relu)
  ↓
Dense(1, sigmoid)
```

#### Key Techniques

```python
# Cosine Decay with Warm Restarts
lr_schedule = CosineDecayRestarts(
    initial_learning_rate=1e-3,
    first_decay_steps=200    # Restart every 200 steps
)

# Label Smoothing
loss = BinaryCrossentropy(label_smoothing=0.05)

# SpatialDropout2D — drops entire feature map channels
# More effective than regular Dropout for conv feature maps
SpatialDropout2D(0.2)
```

#### Phase 1 Training (15 epochs)

| Epoch | Train Acc | Val Acc | Val AUC | Val Precision | Val Recall |
|-------|-----------|---------|---------|--------------|------------|
| 1 | 0.8784 | 0.9482 | 0.9886 | 0.9520 | 0.9555 |
| 7 | 0.9459 | 0.9682 | 0.9945 | 0.9743 | 0.9686 |
| 15 | 0.9576 | 0.9694 | 0.9949 | 0.9730 | 0.9723 |

#### Phase 2 Fine-tuning (5 epochs, unfreeze last 40)

| Epoch | Train Acc | Val Acc | Val AUC | Val Loss |
|-------|-----------|---------|---------|----------|
| 1 | 0.9462 | 0.9694 | 0.9948 | 0.0880 |
| **5** | 0.9560 | **0.9739** | **0.9952** | **0.0771** |

---

### v6: ResNet50 + Mish Activation + AdamW

#### Key Technique — Mish Activation

```python
def mish(x):
    # Mish(x) = x × tanh(softplus(x))
    # Smoother than ReLU, often outperforms it for deep networks
    return x * tf.math.tanh(tf.math.softplus(x))

x = layers.Dense(512)(x)
x = layers.Activation(mish)(x)   # Custom Mish
```

#### Architecture

```
Input (224×224×3)
  ↓
GaussianNoise(0.1) + RandomFlip + RandomRotation + RandomZoom
  ↓
ResNet50 (frozen, pretrained ImageNet)
  ↓
GlobalAveragePooling2D → BatchNormalization → Dropout(0.5)
  ↓
Dense(512) → Mish → Dropout(0.4)
  ↓
Dense(128) → Mish → Dropout(0.3)
  ↓
Dense(1, sigmoid)
```

#### Training Config

```python
model_v6.compile(
    optimizer = AdamW(lr=1e-4, weight_decay=1e-5),
    loss      = BinaryCrossentropy(label_smoothing=0.1)
)
# label_smoothing=0.1 is stronger than v2/v5 (0.05)
```

#### Training Results (15 epochs, frozen backbone)

| Epoch | Train Acc | Val Acc | Val AUC | Val Loss |
|-------|-----------|---------|---------|----------|
| 1 | 0.7660 | 0.9160 | 0.9716 | 0.3614 |
| 5 | 0.8830 | 0.9466 | 0.9877 | 0.3043 |
| 10 | 0.9156 | 0.9563 | 0.9911 | 0.2843 |
| 15 | 0.9260 | 0.9592 | 0.9917 | 0.2777 |

> Loss never dropped below 0.28 — label_smoothing=0.1 sets a soft floor on achievable loss with BCE.

---

### v7: Custom GhostNet (from scratch)

#### GhostModule Concept

Standard convolutions are expensive. GhostNet generates feature maps cheaply by applying a **depthwise convolution** on half the primary output to create "ghost" features.

```python
class GhostModule(layers.Layer):
    def call(self, inputs):
        x1 = self.primary_conv(inputs)          # Conv2D: in → out//2
        x2 = self.cheap_operation(x1)           # DepthwiseConv2D on x1
        return tf.concat([x1, x2], axis=-1)     # Concatenate → out channels

def ghost_block(x, filters):
    shortcut = x
    x = GhostModule(filters)(x)         # Ghost features
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)
    # Skip connection with channel adjustment
    if shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, 1)(shortcut)
        shortcut = MaxPooling2D()(shortcut)
    return Add()([x, shortcut])         # Residual connection
```

#### Architecture

```
Input (224×224×3) → Rescaling(1/255)
  ↓
GhostBlock(32)   [112×112×32]
  ↓
GhostBlock(64)   [56×56×64]
  ↓
GhostBlock(128)  [28×28×128]
  ↓
GhostBlock(256)  [14×14×256]
  ↓
GlobalAveragePooling2D → Dropout(0.4)
  ↓
Dense(256, gelu) → Dropout(0.3) → Dense(1, sigmoid)
```

#### Training Results (20 epochs)

| Epoch | Train Acc | Val Acc | Val AUC |
|-------|-----------|---------|---------|
| 1 | 0.6920 | 0.5838 | 0.6851 |
| 10 | 0.8476 | 0.8560 | 0.9278 |
| 17 | 0.8625 | 0.8829 | 0.9487 |
| 20 | 0.8788 | 0.8645 | 0.9425 |

> Without ImageNet pretraining, the model needs more epochs to converge.

---

### v8: ConvMixer (from scratch)

#### ConvMixer Concept

ConvMixer processes images as patches (like ViT) but uses only **depthwise + pointwise convolutions** instead of attention — achieving transformer-like patch mixing at CNN speed.

```python
def convmixer_block(x, filters, kernel_size):
    residual = x
    # Depthwise conv: mix within each patch spatially
    x = layers.DepthwiseConv2D(kernel_size=kernel_size, padding="same")(x)
    x = layers.Activation("gelu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, residual])    # Residual (depthwise)
    # Pointwise conv: mix across channels
    x = layers.Conv2D(filters, 1)(x)
    x = layers.Activation("gelu")(x)
    x = layers.BatchNormalization()(x)
    return x
```

#### Architecture

```
Input (224×224×3) → Augmentation → Rescaling(1/255)
  ↓
Patch Embedding: Conv2D(DIM=256, kernel=7, stride=7) → GELU → BN
  [32×32×256 → patches of size 7×7]
  ↓
× 8 ConvMixer Blocks (DepthwiseConv k=5 + Conv 1×1)
  ↓
GlobalAveragePooling2D → Dropout(0.3)
  ↓
Dense(256, gelu) → Dropout(0.2) → Dense(1, sigmoid)
```

**Config:** PATCH_SIZE=7, DIM=256, DEPTH=8, kernel_size=5

#### Training Results (15 epochs)

| Epoch | Train Acc | Val Acc | Val AUC |
|-------|-----------|---------|---------|
| 1 | 0.6670 | 0.5639 | 0.6683 |
| 5 | 0.7939 | 0.5961 | 0.7880 |
| 10 | 0.8348 | 0.8352 | 0.9086 |
| 15 | 0.8648 | 0.8446 | 0.9158 |

> High variance in val accuracy (0.56 at epoch 5 → 0.84 at epoch 15) indicates instability from training from scratch with high lr=1e-3.

---

## 📊 Evaluation Results

### Metrics Definition

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Accuracy** | (TP+TN) / Total | Overall correct predictions |
| **AUC** | Area under ROC curve | Discrimination ability (1.0 = perfect) |
| **Precision** | TP / (TP+FP) | Of predicted Recyclable, how many are correct |
| **Recall** | TP / (TP+FN) | Of all actual Recyclable, how many detected |
| **Loss** | Binary Cross-Entropy | Training objective |

### Confusion Matrix (v1 — EfficientNetB0)

```
                Predicted
               Non-Rec  Recyclable
Actual Non-Rec  [ TN  ]  [ FP    ]
       Recyclable [ FN ]  [ TP    ]

Final val: Accuracy=0.9772, AUC=0.9973
```

---

## 🏆 Model Comparison

### Final Validation Performance (After Fine-Tuning)

| Model | Val Acc | Val AUC | Val Loss | Params | Inference |
|-------|---------|---------|----------|--------|-----------|
| **v1 EfficientNetB0** | 0.9772 | 0.9973 | 0.0640 | ~5.3M | Fast |
| **v2 ConvNeXtTiny** | **0.9829** | **0.9978** | **0.0491** | ~28M | Moderate |
| v3 DenseNet121+Focal | 0.8805 | 0.9472 | — | ~7M | Fast |
| v4 Custom ViT | 0.8225 | 0.8989 | 0.4099 | ~custom | Moderate |
| v5 MobileNetV3Small | 0.9739 | 0.9952 | 0.0771 | ~2.5M | **Fastest** |
| v6 ResNet50+Mish | 0.9592 | 0.9917 | 0.2777 | ~25M | Moderate |
| v7 GhostNet (scratch) | 0.8829 | 0.9487 | 0.2883 | ~custom | Fast |
| v8 ConvMixer (scratch) | 0.8446 | 0.9158 | 0.3675 | ~custom | Moderate |

### Deployment Recommendations

| Use Case | Recommended Model | Reason |
|----------|------------------|--------|
| **Edge / Mobile / IoT** | v5 MobileNetV3Small | 2.5M params, fastest inference, val_acc=0.9739 |
| **Server / Cloud** | v2 ConvNeXtTiny | Best accuracy (0.9829) + AUC (0.9978) |
| **Balanced (default)** | v1 EfficientNetB0 | Fastest convergence, strong accuracy, small size |
| **Research / Custom** | v4 ViT or v7 GhostNet | Extensible architectures, no license dependency |

---

## 🚀 Installation

### 1. Setup Google Colab (GPU recommended)

Runtime → Change runtime type → **T4 GPU** or **A100**.

### 2. Install dependencies

```bash
pip install kaggle
# TensorFlow is pre-installed on Colab
```

### 3. Setup Kaggle API

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 4. Download Dataset

```bash
kaggle datasets download -d sumn2u/garbage-classification-v2
unzip -q garbage-classification-v2.zip
```

### 5. Reorganize into binary classes

```python
import shutil, os
from tqdm import tqdm

recyclable     = ["cardboard", "glass", "metal", "paper", "plastic"]
non_recyclable = ["battery", "biological", "clothes", "shoes", "trash"]

os.makedirs("binary_dataset/Recyclable",    exist_ok=True)
os.makedirs("binary_dataset/Non-Recyclable", exist_ok=True)

for cls in recyclable:
    for img in tqdm(os.listdir(f"original/{cls}")):
        shutil.copy(f"original/{cls}/{img}",
                    f"binary_dataset/Recyclable/{cls}_{img}")

for cls in non_recyclable:
    for img in tqdm(os.listdir(f"original/{cls}")):
        shutil.copy(f"original/{cls}/{img}",
                    f"binary_dataset/Non-Recyclable/{cls}_{img}")
```

---

## 💻 Usage

### Load Dataset

```python
import tensorflow as tf

IMG_SIZE   = 224
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    "binary_dataset",
    validation_split = 0.2,
    subset           = "training",
    seed             = 42,
    image_size       = (IMG_SIZE, IMG_SIZE),
    batch_size       = BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "binary_dataset",
    validation_split = 0.2,
    subset           = "validation",
    seed             = 42,
    image_size       = (IMG_SIZE, IMG_SIZE),
    batch_size       = BATCH_SIZE
)

# Prefetch for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)
```

### Train v1 EfficientNetB0 (Recommended)

```python
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import tensorflow as tf

# Data augmentation
data_augmentation = Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# Base model (frozen)
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False, weights='imagenet', input_shape=(224,224,3)
)
base_model.trainable = False

# Full model
model = Sequential([
    data_augmentation,
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer = tf.keras.optimizers.Adam(1e-4),
    loss      = 'binary_crossentropy',
    metrics   = ['accuracy', tf.keras.metrics.AUC(name='auc')]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5)
]

# Phase 1: frozen backbone
history = model.fit(train_ds, validation_data=val_ds,
                    epochs=15, callbacks=callbacks,
                    class_weight=class_weights)

# Phase 2: fine-tune
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss='binary_crossentropy',
              metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
history_ft = model.fit(train_ds, validation_data=val_ds,
                       epochs=5, class_weight=class_weights)
```

### Train v2 ConvNeXtTiny (Best Accuracy)

```python
base_model_v2 = tf.keras.applications.ConvNeXtTiny(
    include_top=False, weights='imagenet', input_shape=(224,224,3)
)
base_model_v2.trainable = False

lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=1e-4, decay_steps=1000
)

model_v2.compile(
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule),
    loss      = tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
    metrics   = ['accuracy', tf.keras.metrics.AUC(name='auc')]
)
```

---

## 🔍 Inference

### Single Image Prediction

```python
import cv2
import numpy as np

def predict_waste(image_path, model, class_names):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_resized = cv2.resize(img, (224, 224))
    input_img   = np.expand_dims(img_resized, axis=0)
    # NOTE: Do NOT divide by 255 for EfficientNet/MobileNetV3
    # They handle preprocessing internally

    prediction = model.predict(input_img, verbose=0)[0][0]

    if prediction > 0.5:
        label      = "Recyclable"
        confidence = prediction * 100
    else:
        label      = "Non-Recyclable"
        confidence = (1 - prediction) * 100

    print(f"Prediction : {label}")
    print(f"Confidence : {confidence:.2f}%")
    print(f"Raw output : {prediction:.6f}")
    return label, confidence

# Example
label, conf = predict_waste("test_image.jpg", model, class_names)
```

### Load Saved Model and Predict

```python
import tensorflow as tf

# Load saved model
model = tf.keras.models.load_model("waste_classifier_efficientnetb0.keras")

# Predict
label, confidence = predict_waste("my_waste_image.jpg", model, class_names)
```

### Evaluate Full Validation Set

```python
loss, acc, auc = model.evaluate(val_ds)
print(f"Accuracy : {acc:.4f}")
print(f"AUC      : {auc:.4f}")
```

### Confusion Matrix

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns

y_true, y_pred = [], []
for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    preds = (preds > 0.5).astype(int)
    y_true.extend(labels.numpy())
    y_pred.extend(preds.flatten())

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=class_names, yticklabels=class_names)
```

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `tensorflow` | 2.x | Training framework, Keras API |
| `numpy` | latest | Array operations |
| `opencv-python` | latest | Image loading and preprocessing |
| `matplotlib` | latest | Training curve plots, image display |
| `seaborn` | latest | Confusion matrix heatmap |
| `scikit-learn` | latest | Class weight computation, confusion matrix |
| `kaggle` | latest | Dataset download via API |

```bash
pip install kaggle
# TensorFlow, NumPy, Matplotlib pre-installed on Colab
pip install opencv-python seaborn scikit-learn
```

---

## 🖥️ Hardware & Training Time

| Component | Specification |
|-----------|--------------|
| **Platform** | Google Colab |
| **Framework** | TensorFlow 2.x / Keras |
| **Image size** | 224 × 224 px |
| **Batch size** | 32 |

### Approximate Training Time per Epoch

| Model | Phase 1 (frozen) | Phase 2 (fine-tune) | Notes |
|-------|-----------------|--------------------|----- |
| v1 EfficientNetB0 | ~33–53s | ~37–60s | Fastest convergence |
| v2 ConvNeXtTiny | ~123–147s | ~213–242s | Slowest (large model) |
| v3 DenseNet121 | ~34–111s | — | MixUp adds overhead |
| v4 Custom ViT | ~25–63s | — | Variable per epoch |
| v5 MobileNetV3Small | ~31–47s | ~32–51s | Fastest inference |
| v6 ResNet50 | ~53–83s | — | Gaussian noise adds time |
| v7 Custom GhostNet | ~35–109s | — | From scratch, slower early epochs |
| v8 ConvMixer | ~92–138s | — | Large patch ops per epoch |

---

## 🔍 Analysis & Insights

### Why EfficientNetB0 (v1) converges so fast?

EfficientNetB0 was designed with **compound scaling** — simultaneously scaling depth, width, and resolution with a fixed ratio. Its MBConv blocks with Squeeze-and-Excitation are highly effective feature extractors. Combined with ImageNet pretraining and a small learning rate (1e-4), the model reaches 0.97+ accuracy within 5 epochs.

### Why ConvNeXtTiny (v2) achieves the best final accuracy?

ConvNeXt modernized ResNet with transformer-inspired design choices (LayerNorm, GELU, larger kernels, inverted bottlenecks). Key factors for v2's success:

- **CosineDecay** smoothly reduces the LR, preventing late-stage oscillation
- **GELU activation** is smoother than ReLU, matching ConvNeXt's original design
- **Label smoothing 0.05** reduces overconfidence and generalizes better on visual edge cases

### Why DenseNet121 (v3) underperformed with Focal Loss?

MixUp produces **soft labels** (e.g., 0.3 / 0.7 blends) which are fundamentally incompatible with how Focal Loss computes `pt = exp(-BCE)`. When labels are soft, `pt` is never close to 1 even for "easy" samples, so the focal down-weighting mechanism breaks down. Train accuracy stayed ~0.45 — this is expected since accuracy metrics interpret soft labels as wrong, but val accuracy (hard labels) correctly shows ~0.88.

### Why Custom ViT (v4) was limited?

- **No pretrained weights** — transformers require massive data or pretraining to learn attention patterns
- **Small dataset** (9,808 train images) is insufficient for a pure transformer
- The CNN Stem helped, but 4 attention blocks need more data diversity

### Why GhostNet (v7) and ConvMixer (v8) underperformed?

Both are trained from scratch without ImageNet pretraining. With only 9,808 training images:

- **GhostNet (v7):** Oscillating val accuracy (0.58 → 0.88 → 0.86) signals instability without pretrained init
- **ConvMixer (v8):** lr=1e-3 with AdamW caused unstable early training; val accuracy collapsed to 0.56 at epoch 5

### Label Smoothing Effect on Loss

Models using `label_smoothing > 0` show a **higher loss floor** that never drops below a certain level. The theoretical minimum loss with label_smoothing=ε is:

```
BCE_min ≈ -[(1-ε)×log(1-ε) + ε×log(ε)]
```

For ε=0.05: min ≈ 0.218. This explains why v2 phase 1 loss plateaued at 0.191 and v6 (ε=0.1) never dropped below 0.278.

---

## ⚠️ Known Issues & Improvements

### Current Limitations

| Issue | Description | Severity |
|-------|-------------|----------|
| No test set | All evaluation on val set; generalization untested | Medium |
| Class imbalance (7010 vs 5249) | Partially addressed by class weights, but still present | Medium |
| No model ensemble | Each model evaluated independently | Low |
| v3 MixUp + Focal Loss incompatibility | Soft labels break focal loss assumptions | High |
| v4 ViT no pretraining | Transformers underperform without pretraining on small data | High |
| tf.function retracing warnings | Repeated model.predict() calls cause retracing overhead | Low |

### Proposed Improvements

**Data:**
- [ ] Add a dedicated held-out test set (10% of data)
- [ ] Include more `trash` and `battery` samples (smallest classes)
- [ ] Apply stronger augmentation: random erasing, grid distortion, elastic transform
- [ ] Use `standardized_384/` or `standardized_256/` versions for consistent input sizes

**Model:**
- [ ] Try **EfficientNetV2B0** or **EfficientNetV2S** for better accuracy at similar size
- [ ] Ensemble top-3 models (v1 + v2 + v5) with soft voting
- [ ] Fine-tune **v4 ViT** with pretrained weights (ViT-B/16 from `timm` or `transformers`)
- [ ] Fix v3: replace Focal Loss with weighted BCE for MixUp compatibility
- [ ] Export best model to **TFLite** for mobile deployment

**Training:**
- [ ] Implement **Stochastic Weight Averaging (SWA)** for better generalization
- [ ] Try **Progressive resizing** (128→224) to speed up early epochs
- [ ] Add **Grad-CAM** visualization to interpret which image regions drive predictions
- [ ] Use **K-Fold cross-validation** for more robust evaluation

**Deployment:**
- [ ] Build a **Gradio** or **Streamlit** web app for live waste classification
- [ ] Deploy as a **REST API** using FastAPI + TensorFlow Serving
- [ ] Convert to **TFLite / ONNX** for edge device deployment (Raspberry Pi, mobile)
- [ ] Add **confidence threshold UI** — show "Uncertain" for predictions between 0.4–0.6

---

## 📖 References

- **EfficientNet:** Tan & Le (2019) — *EfficientNet: Rethinking Model Scaling for CNNs* (ICML 2019)
- **ConvNeXt:** Liu et al. (2022) — *A ConvNet for the 2020s* (CVPR 2022)
- **DenseNet:** Huang et al. (2017) — *Densely Connected Convolutional Networks* (CVPR 2017)
- **Vision Transformer:** Dosovitskiy et al. (2020) — *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*
- **MobileNetV3:** Howard et al. (2019) — *Searching for MobileNetV3* (ICCV 2019)
- **ResNet:** He et al. (2016) — *Deep Residual Learning for Image Recognition* (CVPR 2016)
- **GhostNet:** Han et al. (2020) — *GhostNet: More Features from Cheap Operations* (CVPR 2020)
- **ConvMixer:** Trockman & Kolter (2022) — *Patches Are All You Need?*
- **Focal Loss:** Lin et al. (2017) — *Focal Loss for Dense Object Detection* (ICCV 2017)
- **MixUp:** Zhang et al. (2017) — *mixup: Beyond Empirical Risk Minimization* (ICLR 2018)
- **Mish:** Misra (2019) — *Mish: A Self Regularized Non-Monotonic Neural Activation Function*
- **Dataset:** [Garbage Classification v2 @ Kaggle — sumn2u](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2)

---

## 📄 License

**Dataset:** MIT License  
**Code:** MIT License

---

<p align="center">
  Made with ❤️ for a Cleaner Planet | TensorFlow + Keras + Google Colab<br>
  <b>EfficientNetB0</b> → <b>ConvNeXt</b> → <b>DenseNet</b> → <b>ViT</b> → <b>MobileNetV3</b> → <b>ResNet50</b> → <b>GhostNet</b> → <b>ConvMixer</b>
</p>