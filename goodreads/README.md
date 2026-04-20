# **goodreads** — Data Analysis Story  

---

## Overview  
The *goodreads* dataset contains **10,000** book‑level records across **23** attributes, blending identifiers (e.g., `book_id`, `goodreads_book_id`) with bibliographic details (`isbn13`, `original_publication_year`) and a rich set of rating metrics (`average_rating`, `ratings_count`, `ratings_1`‑`ratings_5`).  

Key numeric fields:  

| Column | Description | Typical Range |
|--------|-------------|---------------|
| `average_rating` | Mean user rating (1‑5) | 1.0 – 5.0 |
| `ratings_count` | Total number of ratings | 0 – 2 M |
| `ratings_1`‑`ratings_5` | Counts per star level | 0 – 2 M |
| `work_ratings_count` | Ratings aggregated at the *work* level | 0 – 2 M |

The dataset is well‑balanced in size, but a quick outlier scan shows that several columns contain **hundreds of extreme values** (see the *Outlier Box Plots* below).

---

## Analysis Performed  

To uncover relationships and structure in the data we carried out three core steps:

1. **Correlation analysis** – Pearson correlation matrix across all numeric variables.  
2. **Outlier detection** – Box‑plot based identification of values beyond 1.5×IQR.  
3. **Unsupervised clustering** – K‑means (k=3) on scaled numeric features to reveal natural groupings of books.

The correlation matrix is visualized in the heatmap below.

![Correlation Heatmap](correlation_heatmap.png)  

*Figure 1: Pairwise Pearson correlations among numeric variables.*

---

## Key Insights  

### 1. Rating totals are almost identical  

- `ratings_count` ↔ `work_ratings_count` – **0.995** correlation.  
- Both also correlate strongly with `ratings_4` (**0.978**) and `ratings_5` (**≈0.967**).  

> **Interpretation:** The number of total ratings a book receives is essentially a proxy for the volume of 4‑ and 5‑star votes. This suggests that most readers who rate a book tend to give it a high score, and the “middle‑ground” 1‑3 star counts are comparatively small.

### 2. Identifier redundancy  

- `goodreads_book_id` ↔ `best_book_id` – **0.967** correlation.  
- `work_id` shows modest correlation with rating aggregates, indicating that a *work* (the intellectual property) often gathers similar audience attention across editions.

### 3. Publication year outliers  

- Over **1,000** rows are flagged as outliers in `original_publication_year`. Many of these are **future dates** or **zero/blank years**, hinting at data‑entry errors or placeholder values.  

### 4. Rating distribution skew  

- Box plots reveal that *ratings_5* has a far‑right tail extending beyond 1 M, whereas *ratings_1*–*ratings_3* cluster tightly near zero.  
- **Average rating** itself has 158 outliers, with a noticeable spike of books rated **>4.5** despite modest rating counts, likely best‑sellers or recent releases with enthusiastic early adopters.

![Outlier Box Plots](outlier_boxplots.png)  

*Figure 2: Box‑plot view of numeric columns highlighting outlier counts.*

---

## Cluster Analysis  

Applying K‑means on standardized numeric features produced **three distinct clusters**:

| Cluster | Size | Dominant traits |
|---------|------|-----------------|
| **0** | 2,524 | Mid‑range rating counts, average `average_rating` ≈ **3.8**. Books tend to be older titles (median year ≈ 1995). |
| **1** *(largest)* | 7,394 | Very high `ratings_count` and `work_ratings_count`, with `ratings_4` and `ratings_5` driving the totals. These are the **popular, highly‑rated** titles (average rating ≈ **4.4**). |
| **2** | 82 | Extremely low rating counts but unusually high **average_rating** (often **≥4.8**). Likely **niche or newly released** books with few reviews but strong early sentiment. |

The clusters are visualized in a 2‑D PCA projection:

![Cluster Plot](cluster_plot.png)  

*Figure 3: K‑means clustering of books (PC1 vs. PC2). Colors denote the three clusters.*

**Takeaway:** The overwhelming majority of books belong to the “mass‑appeal” cluster (1). A small, elite group (2) enjoys disproportionate praise despite limited exposure, presenting a potential **early‑adopter** market.

---

## Implications  

1. **Recommendation Engine Design**  
   - Because total rating counts are essentially interchangeable with 4‑ and 5‑star counts, a simple popularity metric (e.g., `ratings_count`) can serve as a reliable proxy for quality.  
   - However, to surface hidden gems (Cluster 2), combine **average rating** with a **minimum rating‑count threshold** (e.g., ≥ 20) to avoid over‑promoting items with just a handful of perfect scores.

2. **Data‑quality initiatives**  
   - The sheer volume of outliers in identifier fields and `original_publication_year` calls for a **clean‑up pipeline**:  
     - Replace zero/negative years with `NULL` or impute from external bibliographic APIs.  
     - Ensure `goodreads_book_id` and `best_book_id` are stored as separate, non‑redundant keys.  

3. **Marketing focus**  
   - Cluster 1 books are natural candidates for **best‑seller promotions** and cross‑selling.  
   - Cluster 0 contains older titles with moderate ratings; they may benefit from **re‑edition campaigns** or **author spotlights** to rejuvenate interest.  
   - Cluster 2’s high‑praise, low‑exposure titles represent an **opportunity for curated “rising star” collections**, potentially driving early sales and reviews.

4. **Modeling considerations**  
   - When building predictive models (e.g., rating prediction), **drop one of the highly collinear variables** (`ratings_count`, `work_ratings_count`, `ratings_4`) to reduce multicollinearity.  
   - Use **principal component analysis** or **regularization** (Ridge/Lasso) to handle the remaining correlated features.

---

**Bottom line:** The *goodreads* dataset reveals a clear dichotomy between sheer volume of ratings and the rarity of truly high‑scoring, low‑volume books. By cleaning identifier anomalies, leveraging the strong rating‑count signals, and paying special attention to the small high‑praise segment, stakeholders can build more accurate recommendation systems, targeted marketing strategies, and robust data pipelines.