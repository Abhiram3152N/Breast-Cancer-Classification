#  Breast Cancer Classification Project (Full Pipeline)

## 📌 Project Overview
This project implements an end-to-end Machine Learning pipeline to classify breast cancer tumors as **Malignant (0)** or **Benign (1)**. 

The goal was to build a robust classifier by comparing four different algorithms: **Logistic Regression, Random Forest, SVM, and Gradient Boosting**. The project includes a full cycle of Data Analysis, Preprocessing, Hyperparameter Tuning (Grid Search), and Model Evaluation.

---

## 📂 Dataset
* **Source:** [Wisconsin Breast Cancer Dataset](https://archive.ics.uci.edu/ml/datasets/breast+cancer+wisconsin+(diagnostic)) (Loaded via `sklearn.datasets`)
* **Samples:** 569
* **Features:** 30 numeric attributes (Radius, Texture, Perimeter, Area, Smoothness, etc.)
* **Target:** Binary Class (Malignant vs. Benign)

---

## ⚙️ Project Pipeline
The project follows a standard Machine Learning workflow:

1.  **Data Loading:** Fetching data from Scikit-Learn.
2.  **Exploratory Data Analysis (EDA):**
    * Checking for missing values (None found).
    * Correlation Analysis (Heatmap).
    * Class Balance check.
3.  **Preprocessing:**
    * **Train/Test Split:** 80% Training, 20% Testing.
    * **Scaling:** Applied `StandardScaler` to normalize features (crucial for SVM and Logistic Regression).
4.  **Model Building:** Implemented 4 classifiers.
5.  **Hyperparameter Tuning:** Used `GridSearchCV` to find optimal parameters (e.g., `C`, `n_estimators`, `kernel`).
6.  **Evaluation:** Compared models using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

---

## 📊 Visualizations

### 1. Correlation Heatmap
*Visualizing relationships between features to identify high collinearity.*
![Correlation Heatmap](images/heatmap_example.png)
*(Note: Replace this with your actual screenshot)*

### 2. ROC Curve Comparison
*Comparing the True Positive Rate vs. False Positive Rate for all models.*
![ROC Curve](images/roc_curve_example.png)
*(Note: Replace this with your actual screenshot)*

---

## 🚀 How to Run

### Prerequisites
Ensure you have Python installed. Install the dependencies using:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn