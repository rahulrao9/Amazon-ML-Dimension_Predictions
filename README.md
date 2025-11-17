# Amazon ML– Automated Measurement Extraction from Product Images

This repository provides a complete, end-to-end system for extracting **physical and technical product measurements** (height, width, depth, weight, voltage, etc.) from Amazon product images using a hybrid pipeline of **OCR**, **computer vision**, **unit parsing**, and a custom neural architecture called **BRAIN** (Bilinear Reasoning Attention Integration Network).

The project addresses the challenge of extracting structured numerical attributes from noisy product images where measurements often appear as text embedded inside the image.

---

## 🚀 Project Overview

The pipeline consists of two major components:

### **1. Measurement Extraction (Notebook A)**  
Extracts all numerical attributes from product images. Steps include:
- OCR-based text detection and bounding box merging  
- Parsing of measurements (`value + unit`)  
- Normalizing and canonicalizing units  
- Splitting into:
  - **Dimensional attributes**: `height`, `width`, `depth`
  - **Non-dimensional attributes**: `weight`, `wattage`, `voltage`, `volume`, etc.
- Generating **EfficientNet-B3 embeddings** for dimensional attributes
- Computing **z-bar priors** (group-wise normalization statistics)

Output files:
- `stage1_partX.csv` → training data for dimensional model  
- `non_dim_partX.csv` → normalized non-dimensional attributes  

---

### **2. Dimensional Classification with BRAIN (Notebook B)**  
Trains the **BRAIN model** to classify OCR-extracted dimensional values into:
- Height
- Width
- Depth

![src](https://github.com/rahulrao9/Amazon-ML-Dimension_Predictions/blob/main/imgs/img1.png)
![src](https://github.com/rahulrao9/Amazon-ML-Dimension_Predictions/blob/main/imgs/img2.png)


The model uses:
- A 1536-d EfficientNet visual embedding  
- A 4-d normalized z-bar prior  
- Bilinear interaction to combine features  
- 8192-d reasoning layer  
- Final 3-way classifier  

This model resolves ambiguity when OCR text alone cannot determine whether a value refers to height, width, or depth.

Output files:
- `BRAIN_final.pth`
- `brain_sample_preds.csv`

---

## 🧠 BRAIN Architecture Summary

- **Inputs**  
  - EfficientNet-B3 embedding: `1536-d`  
  - z-bar normalized vector: `4-d`  

- **Core Idea**  
  Use a **bilinear outer-product** to capture multiplicative interaction between visual spatial cues and normalized size priors.

- **Outputs**  
  - Class probabilities for: `height`, `width`, `depth`

This approach outperforms simple concatenation models by capturing orientation-sensitive relationships.

---
