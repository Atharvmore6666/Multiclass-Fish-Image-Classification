# Multiclass-Fish-Image-Classification
Deep learning project using CNN &amp; transfer learning to classify fish species. Includes data preprocessing, model comparison, and Streamlit app for real-time predictions.        



# 🐟 Multiclass Fish Image Classification

## 📌 Project Overview
This project focuses on classifying fish images into multiple categories using **Deep Learning**.  
We trained a **Custom CNN** and experimented with multiple **pre-trained models** such as **MobileNetV2** and **NASNetMobile** to identify the most effective architecture for deployment.  
The final model is integrated into an interactive **Streamlit web app** that allows users to upload an image and get instant predictions with confidence scores.

---

## 🎯 Problem Statement
Identifying fish species from images is challenging due to varying lighting, camera quality, angles, and similarities between species.  
In this project, we aim to:
- Develop accurate deep learning models to classify fish images into multiple categories.
- Handle **class imbalance** for rare fish species using **class weighting**.
- Compare different architectures in terms of **accuracy, speed, and deployment feasibility**.
- Deploy the best-performing model in a user-friendly **Streamlit app**.

---

## 📊 Comparative Analysis

| Model        | Val Accuracy | Training Speed | Model Size | Confusion Matrix Accuracy | Streamlit Suitability |
|--------------|--------------|----------------|------------|---------------------------|-----------------------|
| **Custom CNN**   | ~91%        | ⭐⭐⭐⭐         | Medium     | Good                      | Moderate              |
| **MobileNetV2**  | ~95%        | ⭐⭐⭐⭐⭐        | Light      | Best                      | ✅ Best choice        |
| **NASNetMobile** | ~93%        | ⭐⭐           | Heavy      | Strong                    | Good but slower       |

---

## 🚀 Features
- **Multiple Model Training:** Custom CNN + Pretrained Transfer Learning models.
- **Class Imbalance Handling:** Implemented `class_weight` to improve prediction for rare species.
- **Visual Evaluation:** Accuracy/Loss curves, confusion matrix, and classification report.
- **Deployment Ready:** Streamlit app for real-time predictions.

---

## 🗂 Dataset
- Fish images categorized into multiple species.
- Loaded via **TensorFlow ImageDataGenerator** with augmentation.
- Includes underrepresented classes such as *animal fish bass* with special handling.

---

## 🛠 Tech Stack
- **Python**
- **TensorFlow / Keras**
- **Scikit-learn**
- **Matplotlib & Seaborn**
- **Streamlit**

---

## 📦 Installation
```bash
# Clone repository
git clone https://github.com/yourusername/fish-classification.git
cd fish-classification

# Install dependencies
pip install -r requirements.txt

