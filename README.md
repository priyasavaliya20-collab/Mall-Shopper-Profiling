<img width="2048" height="682" alt="pic" src="https://github.com/user-attachments/assets/3b201332-9cb6-4a99-a29b-e98c36851ec9" />#  🛍️ Mall Shopper Profiling

<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/3a68b68d-a94b-495a-b921-f70d4fe2ecf3" />





---

## 📄 Problem Statement

A shopping mall wants to understand its customers and plan targeted marketing instead of sending the same offer to everyone. Using the Mall Customers dataset (200 customers, 5 columns), this project builds clustering models that group shoppers by **Annual Income** and **Spending Score** and turns each group into a retail persona.

The work covers EDA, feature engineering, scaling and feature selection (2D vs 4 features), K-Means (Elbow and Silhouette), Agglomerative Hierarchical Clustering (dendrogram), DBSCAN (k-distance plot and grid search), algorithm comparison, business recommendations and a saved model pipeline for scoring new shoppers.

---

## 📂 Project Files

| 📄 File | 📌 Description |
|---|---|
| 📓 `Mall_Shopper_Profiling.ipynb` | Main notebook: EDA, preprocessing, clustering, comparison, insights, pipeline |
| 📊 `Mall_Customers.csv` | Mall Customers dataset (200 rows × 5 columns) |
| 📦 `mall_scaler.pkl` | Saved `StandardScaler` (Income, Spending Score) |
| 🤖 `mall_segmentation_model.pkl` | Saved final K-Means model (k = 5) |
| 📝 `summary_report.md` | Short project summary report |
| 🖼️ `Visuals/` | Charts used in this README |
| 📘 `README.md` | Project documentation |

---

## 🛠 Tools Used

<div>
<img src="https://img.shields.io/badge/Python-6D4BC3?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Jupyter%20Notebook-9A6B2F?style=for-the-badge&logo=jupyter&logoColor=white"/>
<img src="https://img.shields.io/badge/Pandas-252B50?style=for-the-badge&logo=pandas&logoColor=white"/>
<img src="https://img.shields.io/badge/NumPy-3B6FC4?style=for-the-badge&logo=numpy&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-1B7F91?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/SciPy-34488A?style=for-the-badge&logo=scipy&logoColor=white"/>
<img src="https://img.shields.io/badge/Matplotlib-4B3A80?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Seaborn-17566A?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/K--Means-8A5FD6?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Hierarchical-238E9C?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/DBSCAN-B07D2E?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/PCA-4A74D9?style=for-the-badge&logoColor=white"/>  
![Joblib](https://img.shields.io/badge/Joblib-9f1239?style=flat-square)
 
</div>



---

## 🎬 Project Demo
<a href="https://drive.google.com/file/d/1ncgImj22ebcpsuq5RxC01Ynfrk4Avngk/view?usp=sharing">
  <img src="https://img.shields.io/badge/WATCH%20DEMO-GOOGLE%20DRIVE-8A5FD6?style=for-the-badge&logo=googledrive&logoColor=white&labelColor=252B50"/>
</a>


## 🧬 Part 1 : Dataset Loading & Exploratory Data Analysis


<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/1b2d250c-fb03-450e-815e-ee7c083aa377" />








### 1.1 Load & Inspect
```python
df = pd.read_csv("Mall_Customers.csv")      # (200, 5)
```
🎯 **Insight:** 4 numerical columns and 1 categorical column (Gender), with no missing values. There are 112 female and 88 male customers.

### 1.2 Summary Statistics

| Feature | Mean | Min | Median | Max |
|---|---|---|---|---|
| Age | 38.85 | 18 | 36 | 70 |
| Annual Income (k$) | 60.56 | 15 | 61.5 | 137 |
| Spending Score (1-100) | 50.20 | 1 | 50 | 99 |

### 1.3 Gender-Wise Comparison
🎯 **Insight:** Male customers have a slightly higher average age (39.81) and income (62.23 k$). Female customers have a higher average spending score (51.53).

### 1.4 Correlation
🎯 **Insight:** Age and Spending Score have a negative correlation (-0.33), while Annual Income and Spending Score have almost no linear correlation (0.01). Their scatter plot still shows clear customer groups, which is why clustering works well here.

---

## 🔧 Part 2 : Feature Engineering & Preprocessing


<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/e98afc03-381d-46bf-9826-4ed4f152b31a" />






### 2.1 Encode Gender
```python
df["Gender_enc"] = df["Gender"].map({"Female": 0, "Male": 1})
```

### 2.2 Engineered Features

| Feature | Method | Groups |
|---|---|---|
| `IncomeGroup` | `pd.qcut(q=3)` | Low (70), Medium (64), High (66) |
| `AgeGroup` | `pd.cut` | Young (38), Adult (84), Middle-Aged (49), Senior (29) |
| `SpendingCategory` | `pd.cut` | Low (49), Medium (94), High (57) |

### 2.3 Select Two Feature Sets

| Experiment | Features |
|---|---|
| **A: 2D** | `AnnualIncome`, `SpendingScore` |
| **B: Multi-dimensional** | `Age`, `AnnualIncome`, `SpendingScore`, `Gender_enc` |

### 2.4 Scale Features
```python
scaler_2d = StandardScaler()
X_2d_scaled = scaler_2d.fit_transform(X_2d)
```
🎯 **Insight:** K-Means and DBSCAN are distance based. Scaling to mean 0 and standard deviation 1 stops one feature from dominating the distance.

---

## 📐 Part 3: K-Means Clustering

<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/936b5e66-86cc-47e7-b70c-95ecd5a627a6" />






### 3.1 Elbow Method & Silhouette Score
```python
for k in range(2, 11):
    model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
```
🎯 **Insight:** Inertia drops sharply up to k = 5 (108.92 → 65.57 from k = 4 to 5) and then flattens. The silhouette score peaks at **0.5547 at k = 5**, so both methods agree.

### 3.2 2D vs Multi-Dimensional Clustering

| Experiment | Silhouette Score |
|---|---|
| 2D (Income + Spending) | **0.5547** |
| 4 features (Age, Income, Spending, Gender) | 0.3144 |

🎯 **Insight:** Adding Age and Gender weakens cluster separation, so the 2D model was used. Age and Gender are kept only to profile the clusters.

### 3.3 Final Model
```python
kmeans_2d = KMeans(n_clusters=5, init="k-means++", n_init=20, max_iter=500, random_state=42)
df["KMeans_Cluster"] = kmeans_2d.fit_predict(X_2d_scaled)
```


### 3.4 Cluster Profile & Retail Personas

| Cluster | Persona | Customers | Avg Age | Avg Income (k$) | Avg Spending Score |
|---|---|---|---|---|---|
| 0 | ⚖️ Balanced Shoppers | 81 | 42.72 | 55.30 | 49.52 |
| 1 | 💎 Big Spenders | 39 | 32.69 | 86.54 | 82.13 |
| 2 | 🎉 Young Aspirers | 22 | 25.27 | 25.73 | 79.36 |
| 3 | 💼 Affluent Careful Spenders | 35 | 41.11 | 88.20 | 17.11 |
| 4 | 🪙 Budget Shoppers | 23 | 45.22 | 26.30 | 20.91 |

🎯 **Insight:** The largest group is Balanced Shoppers (81 of 200). Young Aspirers are the youngest group, with an average age of about 25.

---

## 🌳 Part 4: Agglomerative Hierarchical Clustering


<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/0d213107-216f-4644-9677-0004f02888ec" />






### 4.1 Dendrogram
```python
linkage_matrix = linkage(X_2d_scaled, method="ward")
```
🎯 **Insight:** Cutting at a distance of 6.9 gives 5 clusters.

### 4.2 Linkage Comparison

| Linkage | Silhouette Score |
|---|---|
| **Ward** | **0.5538** |
| Complete | 0.5531 |
| Average | 0.4794 |

### 4.3 Hierarchical Cluster Profile

| Cluster | Persona | Customers | Avg Age | Avg Income (k$) | Avg Spending Score |
|---|---|---|---|---|---|
| 0 | 💼 Affluent Careful Spenders | 32 | 41.00 | 89.41 | 15.59 |
| 1 | 💎 Big Spenders | 39 | 32.69 | 86.54 | 82.13 |
| 2 | ⚖️ Balanced Shoppers | 85 | 42.48 | 55.81 | 49.13 |
| 3 | 🎉 Young Aspirers | 21 | 25.33 | 25.10 | 80.05 |
| 4 | 🪙 Budget Shoppers | 23 | 45.22 | 26.30 | 20.91 |

🎯 **Insight:** Hierarchical clustering finds the same five segments. **196 of 200 customers (98%)** fall in the same segment as K-Means; only 4 border customers differ.

---

## 🔵 Part 5: DBSCAN Clustering

<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/2729e6a8-98f4-45d1-8559-9f87b07eb722" />







### 5.1 Parameter Tuning
```python
eps_values = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
min_samples_values = [3, 4, 5, 7, 10]
```
The initial k-distance plot suggested `eps = 0.35` (7 clusters, 16 noise points). A grid search over `eps` and `min_samples` was then run and scored by silhouette.

| eps | min_samples | Silhouette |
|---|---|---|
| 0.2 | 3 | 0.470 |
| 0.4 | 3 | 0.395 |
| 0.4 | 5 | 0.478 |
| 0.4 | 7 | 0.495 |
| **0.4** | **10** | **0.597** |

### 5.2 Final Model
```python
dbscan_final = DBSCAN(eps=0.4, min_samples=10, metric="euclidean")
```
🎯 **Insight:** The best setting gives 4 clusters and **51 noise points (25.5%)**. The score is high, but a quarter of customers are left without a segment.

---

## 📈 Part 6: Algorithm Comparison & Business Insights

<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/ffced22d-b732-4009-926d-8affe312cadc" />







| Algorithm | Clusters | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Noise |
|---|---|---|---|---|---|
| 🏆 **K-Means** | 5 | 0.555 | 0.572 | 248.6 | 0% |
| Hierarchical (Ward) | 5 | 0.554 | 0.578 | 244.4 | 0% |
| DBSCAN | 4 | 0.597 | 0.473 | 263.6 | 25.5% |

### Stability Check
K-Means was run with 5 different random seeds (0, 7, 21, 42, 99). The silhouette score was **0.5547 every time (std = 0.0)**.

🎯 **Insight:** DBSCAN ranks first on all three internal metrics, but it drops 25.5% of customers as noise. **K-Means is recommended for deployment**: it assigns every customer, is perfectly stable and is easy to explain. Hierarchical is almost identical.

---

### 💡 Business Insights & Recommendations

| Segment | Customers | Recommended Marketing Action |
|---|---|---|
| 💎 Big Spenders | 39 | Exclusive memberships, premium rewards and VIP shopping benefits |
| 💼 Affluent Careful Spenders | 35 | Personalised recommendations and premium product offers |
| 🎉 Young Aspirers | 22 | Loyalty points, discounts, trend-based events and budget-friendly promotions |
| 🪙 Budget Shoppers | 23 | Seasonal discounts, affordable bundles and special sales |
| ⚖️ Balanced Shoppers | 81 | Regular discounts, shopping rewards and festival offers |

🎯 **Insight:** Segment-wise campaigns help the mall use its promotion budget better and improve customer engagement.

---

## 🚀 Part 7: Pipeline & Deployment


<img width="2048" height="682" alt="pic" src="https://github.com/user-attachments/assets/0848a9a6-9ccd-4a06-8e7d-601835e8d412" />






The final scaler and model are saved with `joblib` and can segment new shoppers.

```python
import joblib

scaler = joblib.load("mall_scaler.pkl")
model  = joblib.load("mall_segmentation_model.pkl")

persona_names = {0: "Balanced Shoppers", 1: "Big Spenders", 2: "Young Aspirers",
                 3: "Affluent Careful Spenders", 4: "Budget Shoppers"}

new = pd.DataFrame([{"AnnualIncome": 30, "SpendingScore": 85}])
label = model.predict(scaler.transform(new))[0]
print(persona_names[label])        # Young Aspirers
```

| Annual Income (k$) | Spending Score | Predicted Persona |
|---|---|---|
| 30 | 85 | 🎉 Young Aspirers |
| 90 | 80 | 💎 Big Spenders |
| 55 | 50 | ⚖️ Balanced Shoppers |
| 25 | 20 | 🪙 Budget Shoppers |

> ⚠️ The scaler was fitted on a DataFrame with columns `AnnualIncome` and `SpendingScore`, so pass the input with those exact column names.

---

## 📂 Project Workflow

```
EDA              →  Summary stats, gender comparison, correlation
Feature Eng.     →  Gender encoding, IncomeGroup / AgeGroup / SpendingCategory
Scaling          →  StandardScaler, 2D vs 4-feature experiments
K-Means          →  Elbow, Silhouette, stability check, personas
Hierarchical     →  Dendrogram (Ward), linkage comparison
DBSCAN           →  k-distance plot, grid search, noise detection
Comparison       →  Silhouette, Davies-Bouldin, Calinski-Harabasz
Business         →  Segment-wise marketing actions
Deployment       →  joblib scaler + model, scoring new shoppers
```

---

## ⚙️ Installation & Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy joblib jupyter
jupyter notebook "Mall_Shopper_Profiling.ipynb"
```
📌 Keep `Mall_Customers.csv` in the same folder as the notebook.

---

## ✅ Next Steps

- [ ] Add behavioural data such as visit frequency, dwell time and purchase history
- [ ] Use semi-supervised methods once some shoppers are labelled through surveys
- [ ] Build a real-time persona tagging API (e.g. FastAPI) for the mall app
- [ ] Build a dashboard for mall management
- [ ] Re-run the segmentation periodically as shopper behaviour changes

---



🙏 Thank you for exploring this project! ⭐ Star the repository if you found it helpful.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:9f1239,100:0f766e&height=100&section=footer" alt="footer"/>

</div>
