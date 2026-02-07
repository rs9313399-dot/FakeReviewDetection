
---

## 📊 Dataset Description
The dataset consists of **1000 labeled product reviews**.

| Column | Description |
|------|------------|
| review | Text of the product review |
| label | 1 → Genuine Review, 0 → Fake Review |

---

## ⚙️ Methodology
1. Dataset collection and labeling  
2. Text preprocessing  
   - Lowercasing  
   - Stopword removal  
   - TF-IDF vectorization  
3. Model training  
   - Logistic Regression  
   - Naive Bayes  
   - Support Vector Machine (SVM)  
4. Model evaluation using:
   - Accuracy  
   - Precision  
   - Recall  
   - F1-Score  
5. Best model deployment using Flask API

---

## 📈 Model Performance
After evaluation, the following results were obtained:

| Model | Accuracy |
|-----|----------|
| Logistic Regression | High |
| Naive Bayes | Medium |
| SVM | Best |

SVM achieved the highest overall accuracy and was selected for deployment.

---

## ▶️ How to Run the Project

### 1️⃣ Backend
```bash
cd backend
python model.py
python evaluate.py
python app.py
