# media — Data Analysis Story  

## Overview  
The **media** dataset contains **2,652** observations of eight variables, three of which are numeric measures of performance: **overall**, **quality**, and **repeatability**.  These metrics are commonly used by content platforms to judge how well media assets satisfy audiences and how consistently they deliver value.  

Key descriptive facts:  

- **Rows:** 2,652  
- **Columns:** 8 (including the three numeric scores)  
- **Numeric columns:** `overall`, `quality`, `repeatability`  

Our analysis focuses on the relationships among the three scores, the presence of extreme values, and the natural groupings (clusters) that emerge from the data.

## Analysis Performed  
We began by quantifying pair‑wise relationships with a Pearson correlation matrix and visualising it as a heatmap.  

![Correlation Heatmap](correlation_heatmap.png)  

The matrix revealed:

| Pair | Correlation |
|------|-------------|
| overall ↔ quality | **0.83** |
| overall ↔ repeatability | **0.51** |
| quality ↔ repeatability | **0.31** |

All three correlations are positive, with the strongest link between **overall** and **quality**, indicating that higher perceived quality usually drives a higher overall rating. The moderate link with **repeatability** suggests consistency matters, but less so than quality.

## Key Insights  
### Outlier Detection  
Box‑plot visualisations highlighted extreme observations that could distort averages or model training.  

![Outlier Box Plots](outlier_boxplots.png)  

- **overall:** 1,216 outliers – more than 45 % of the data lie far from the central tendency, hinting at a bimodal or highly skewed distribution.  
- **quality:** 24 outliers – comparatively few, suggesting a tighter consensus on quality.  
- **repeatability:** 0 outliers – this metric is tightly clustered, reinforcing its modest correlation with the other scores.

The abundance of **overall** outliers signals that some media items are either exceptionally well‑received or profoundly disliked, a pattern worth exploring (e.g., genre, length, or release date).

### Correlation Take‑aways  

- **Quality drives overall perception.** Initiatives that improve production value, storytelling, or visual fidelity are likely to boost overall scores.  
- **Repeatability adds a modest lift.** Consistency (e.g., reliable streaming quality, predictable release cadence) helps but does not compensate for low quality.  
- **Low correlation between quality and repeatability** implies they capture distinct dimensions; both should be monitored separately.

## Cluster Analysis  
To uncover sub‑populations, we applied a K‑means algorithm (k = 3) on the three numeric scores and plotted the results.  

![Cluster Plot](cluster_plot.png)  

**Cluster composition**

| Cluster | Size (rows) | Typical Score Profile |
|---------|-------------|-----------------------|
| **0** | 1,315 | Mid‑range overall, moderate quality, low repeatability |
| **1** | 568 | High overall, high quality, high repeatability (the “premium” group) |
| **2** | 769 | Low overall, low quality, mixed repeatability (the “underperformers”) |

The visual separation confirms that the dataset naturally splits into **high‑performers**, **average performers**, and **low‑performers**.  

## Implications  

1. **Prioritise quality improvements** – Since `overall` is most strongly tied to `quality`, investments in content creation, editing, and post‑production will have the greatest impact on audience satisfaction.  

2. **Target the “premium” cluster (Cluster 1)** – This group already enjoys high scores across the board. Tailoring marketing and upsell strategies here can maximise revenue with minimal risk.  

3. **Investigate the outlier‑heavy “overall” distribution** – The heavy tail suggests niche content that either wildly succeeds or fails. Segmenting by genre, platform, or promotion spend may reveal a formula for replicating the successes.  

4. **Leverage repeatability as a differentiator** – Although its correlation is modest, the `repeatability` score is clean (no outliers) and could be used as a stable KPI for operational teams focused on delivery reliability.  

5. **Custom interventions for Cluster 2** – The under‑performing cluster may benefit from a quality audit, re‑editing, or even removal from the catalogue if improvement costs outweigh potential gains.  

By aligning product, editorial, and engineering efforts with these data‑driven insights, the media platform can boost overall audience satisfaction, optimise resource allocation, and ultimately drive stronger business outcomes.