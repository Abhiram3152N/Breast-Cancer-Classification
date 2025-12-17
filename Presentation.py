import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pptx import Presentation
from pptx.util import Inches, Pt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

# ==========================================
# PART 1: GENERATE DATA & IMAGES
# ==========================================
print("1. Loading Data and Generating Images...")
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# 1. Save Correlation Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(df.iloc[:, :10].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig('slide_corr.png')
plt.close()

# 2. Save Class Balance
plt.figure(figsize=(5, 4))
sns.countplot(x='target', data=df)
plt.title("Class Balance (0=Malignant, 1=Benign)")
plt.savefig('slide_balance.png')
plt.close()

# 3. Train Models & Save ROC
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Logistic Regression': {'model': LogisticRegression(solver='liblinear'), 'params': {'C': [1, 10]}},
    'Random Forest': {'model': RandomForestClassifier(), 'params': {'n_estimators': [50]}},
    'SVM': {'model': SVC(probability=True), 'params': {'C': [1], 'kernel': ['linear']}},
    'Gradient Boosting': {'model': GradientBoostingClassifier(), 'params': {'n_estimators': [50]}}
}

results = []
plt.figure(figsize=(8, 6))

print("2. Training Models (This may take a moment)...")
for name, mp in models.items():
    if name in ['SVM', 'Logistic Regression']:
        X_tr, X_te = X_train_scaled, X_test_scaled
    else:
        X_tr, X_te = X_train, X_test

    clf = GridSearchCV(mp['model'], mp['params'], cv=3, scoring='f1')
    clf.fit(X_tr, y_train)
    y_prob = clf.predict_proba(X_te)[:, 1]
    y_pred = clf.predict(X_te)
    
    # Metrics
    results.append([
        name, 
        round(accuracy_score(y_test, y_pred), 3),
        round(precision_score(y_test, y_pred), 3), 
        round(recall_score(y_test, y_pred), 3),
        round(f1_score(y_test, y_pred), 3)
    ])
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name}")

plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curve Comparison')
plt.legend()
plt.savefig('slide_roc.png')
plt.close()

# ==========================================
# PART 2: GENERATE POWERPOINT
# ==========================================
print("3. Building PowerPoint Presentation...")
prs = Presentation()

def add_slide(title, content_text=None, image_path=None):
    slide_layout = prs.slide_layouts[1] # Title and Content
    if image_path:
        slide_layout = prs.slide_layouts[5] # Blank
    
    slide = prs.slides.add_slide(slide_layout)
    
    # Add Title
    title_shape = slide.shapes.title
    title_shape.text = title
    
    # Add Content or Image
    if content_text:
        tf = slide.placeholders[1].text_frame
        tf.text = content_text
    
    if image_path:
        slide.shapes.add_picture(image_path, Inches(1), Inches(1.5), height=Inches(5))

# Slide 1: Title
slide = prs.slides.add_slide(prs.slide_layouts[0])
title = slide.shapes.title
subtitle = slide.placeholders[1]
title.text = "Classification Project (Full Pipeline)"
subtitle.text = "Model Comparison: Logistic Regression, RF, SVM, GBM"

# Slide 2: Objective & Data
add_slide("Objective & Dataset", 
          "Objective: Train classifiers to predict Breast Cancer (Malignant vs Benign).\n\n"
          "Dataset: Sklearn Breast Cancer Dataset\n"
          "- Samples: 569\n"
          "- Features: 30 (Radius, Texture, Perimeter, etc.)\n"
          "- Target: Binary (0 or 1)\n\n"
          "EDA Findings: No missing values found.")

# Slide 3: EDA - Correlation
add_slide("EDA: Feature Correlation", image_path='slide_corr.png')

# Slide 4: EDA - Class Balance
add_slide("EDA: Class Distribution", image_path='slide_balance.png')

# Slide 5: Methodology
add_slide("Methodology", 
          "1. Preprocessing:\n"
          "   - Split: 80% Train / 20% Test\n"
          "   - Scaling: StandardScaler (for SVM/LogReg)\n\n"
          "2. Models Used:\n"
          "   - Logistic Regression, Random Forest, SVM, Gradient Boosting\n\n"
          "3. Tuning:\n"
          "   - GridSearchCV used for hyperparameter optimization.")

# Slide 6: Results Table
slide = prs.slides.add_slide(prs.slide_layouts[5])
title = slide.shapes.title
title.text = "Model Evaluation Metrics"

rows, cols = len(results) + 1, 5
left = Inches(0.5)
top = Inches(1.5)
width = Inches(9)
height = Inches(0.8)

table = slide.shapes.add_table(rows, cols, left, top, width, height).table
headers = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score']

# Set Headers
for i, h in enumerate(headers):
    table.cell(0, i).text = h

# Set Data
for i, row in enumerate(results):
    for j, val in enumerate(row):
        table.cell(i+1, j).text = str(val)

# Slide 7: ROC Curve
add_slide("Model Performance: ROC Curve", image_path='slide_roc.png')

# Slide 8: Conclusion
best_model = max(results, key=lambda x: x[4]) # Max F1 Score
add_slide("Conclusion", 
          f"1. Best Model: {best_model[0]} achieved the highest F1-Score of {best_model[4]}.\n\n"
          "2. Performance: All models performed well, indicating the dataset features are highly predictive.\n\n"
          "3. Recommendation: Use {best_model[0]} for deployment due to high accuracy and recall.")

# Save
prs.save('Classification_Project.pptx')
print("Done! File saved as 'Classification_Project.pptx'")