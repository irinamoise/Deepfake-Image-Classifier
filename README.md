# Deepfake Image Classification using Classical Machine Learning Methods

**Author:** Moise Irina  
**Faculty:** Mathematics and Computer Science, University of Bucharest  

---

## 🎯 Project Goal

The goal of this project was to **classify deepfake images** using **classical machine learning methods**.  
Several models were explored (Random Forest, SVM, KNN), multiple types of image features were extracted, and the impact of preprocessing and hyperparameter tuning on model performance was analyzed.

Among all tested models, **Random Forest** achieved the best performance with an **accuracy of 0.82** on the validation set and **0.795** on the test set.

---

## 🧩 Image Preprocessing

1. **Resizing:** All images were resized to `128x128` pixels to standardize the input and reduce computational cost.  
2. **Grayscale conversion:** Applied for certain features (LBP, HOG, gradient).  
3. **Normalization:** Histograms were normalized so that the sum of values equals `1`.

---

## 🧠 Feature Extraction

A combination of handcrafted features was used to describe the images:

- **RGB Color Histograms:** 32 bins per channel (R, G, B).  
- **HSV Histogram:** extracted from the H (hue) channel, 64 bins.  
- **Local Binary Patterns (LBP):** computed on grayscale images, 64 bins.  
- **Gradient (Sobel):** gradient magnitude mean and standard deviation.  
- **Histogram of Oriented Gradients (HOG):** HOG descriptor for each image.

The `extract_features()` function returned a concatenated feature vector containing all these descriptors.

---

## ⚙️ Tested Models

### 🌳 Random Forest (RF)

- **Hyperparameter tuning:** tested `n_estimators = [200, 300, 400, 500]`  
- **Best results:** `n_estimators = 300`  
  - Validation accuracy: **0.82**  
  - Test accuracy: **0.795**  
- Accuracy increased by ~0.06 when raising `n_estimators` from 200 to 300, but decreased for higher values.  
- Random Forest performed best due to its robustness with many features and its ability to reduce overfitting via ensemble averaging.

---

### ⚖️ Support Vector Machine (SVM)

- **Preprocessing:** similar to RF, but better accuracy was obtained with **less preprocessing**, using only RGB histograms.  
- **Hyperparameter tuning:** `GridSearchCV` over `C`, `gamma`, and `kernel`.  
- **Best configuration:** `C = 10`, `kernel = 'rbf'`, `gamma = 'scale'`  
- **Validation accuracy:** ~**0.685**

---

### 👥 K-Nearest Neighbors (KNN)

- **Preprocessing:** same as SVM.  
- **Hyperparameter tuning:**  
  - `n_neighbors = [5, 11, 12, 13, 17]`  
  - `metric = ['manhattan', 'euclidean']`  
  - `weights = ['uniform', 'distance']`  
- Best results were achieved using **Manhattan distance** and **distance-based weights**.  
- **Validation accuracy:** ~**0.582**

---

## 🧪 Hyperparameter Tuning Summary

| Model | Parameters | Validation Accuracy |
|--------|-------------|---------------------|
| Random Forest | `n_estimators = 300` | **0.82** |
| SVM | `C = 10, gamma = 'scale', kernel = 'rbf'` | **0.685** |
| KNN | `n_neighbors = 13, metric = manhattan, weights = distance` | **0.582** |

---

## ⚠️ Failed Attempts & Observations

- Adding **too many features** simultaneously (LBP, HOG, gradient, HSV) decreased accuracy for SVM and KNN due to redundancy and noise.  
- SVM accuracy could not exceed **0.71**, and KNN remained below **0.59**, regardless of scaling or preprocessing.  
- Classical ML models struggle with **complex or large-scale image data**, as **manual feature engineering** may miss relevant details.  
- Feature extraction and training time increase significantly with dataset size.  

**Potential improvements:**
- Use **data augmentation** to make models more robust to image variations.  
- Apply **dimensionality reduction** (e.g., PCA) or **automatic feature selection**.  
- Explore **deep learning models (CNNs)**, which can learn complex visual patterns directly from raw data.

---

## ✅ Conclusions

- **Random Forest** with combined features (RGB, HSV, LBP, gradient, HOG) achieved the best results — **0.82 (validation)** and **0.795 (test)**.  
- **SVM** provided decent but lower performance.  
- **KNN** performed the weakest, but served as a useful baseline.  
- Proper **feature selection** and **hyperparameter tuning** were essential for achieving strong performance with Random Forest.

---

