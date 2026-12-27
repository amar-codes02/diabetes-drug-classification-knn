# 💉 Analysis of Drug Types for Diabetes Management Using KNN

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A machine learning clinical decision-support project using the **K-Nearest Neighbors (KNN)** classification algorithm to analyze patient health indicators and predict suitable medication types.

---

## 📌 Project Overview

This project analyzes patient demographic profiles and clinical features (`drug200.csv`) to recommend optimal drug treatments using KNN (`KNN.ipynb`), paired with an interactive Streamlit dashboard (`app.py`).

Key components:
- **Patient Features**: Age, Sex, Blood Pressure (BP), Cholesterol levels, and Sodium-to-Potassium ratio ($\text{Na/K}$).
- **Data Scaling & Preprocessing**: Feature standardization (`StandardScaler`), categorical encoding, and train-test splitting.
- **Model Optimization**: Elbow method for optimal $K$-neighbor hyperparameter selection.
- **Evaluation**: Accuracy scores, Classification Report (Precision, Recall, F1-Score), and Confusion Matrix heatmap visualization.

---

## 📁 Repository Structure

```text
diabetes-drug-classification-knn/
├── KNN.ipynb     # Primary Jupyter notebook for KNN classification
├── app.py        # Interactive Streamlit web application
├── drug200.csv   # Patient clinical features & drug label dataset
├── LICENSE       # MIT License
└── README.md     # Project documentation
```

---

## 🛠 Installation & Usage

```bash
git clone https://github.com/amar-codes02/diabetes-drug-classification-knn.git
cd diabetes-drug-classification-knn

pip install numpy pandas matplotlib seaborn scikit-learn streamlit jupyter
```

Run the notebook or launch the Streamlit app:
```bash
jupyter notebook KNN.ipynb
# or
streamlit run app.py
```

---

## 📄 License

Licensed under the [MIT License](LICENSE).
