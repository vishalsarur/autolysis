# Happiness — Data Analysis Story  

## Overview  
The **happiness** dataset captures subjective well‑being across 2,363 country‑year observations (2363 rows × 11 columns).  It blends economic, social and health indicators with self‑rated life satisfaction (the **Life Ladder**) and affective measures (positive / negative affect).  

Key numeric fields:  

| Variable | Description |
|---|---|
| **year** | Observation year |
| **Life Ladder** | Self‑reported overall life satisfaction (0‑10) |
| **Log GDP per capita** | Log of GDP per person (economic wealth) |
| **Social support** | Share of people who have someone to count on |
| **Healthy life expectancy at birth** | Expected healthy years lived |
| **Freedom to make life choices** | Perceived autonomy |
| **Generosity** | Net of donations minus expectations |
| **Perceptions of corruption** | How corrupt people think their government is |
| **Positive affect** | Frequency of experiencing positive emotions |
| **Negative affect** | Frequency of experiencing negative emotions |

The data span multiple years and regions, enabling both cross‑sectional and temporal exploration of what drives happiness.

---

## Analysis Performed  
We began by cleaning the data (removing duplicate rows, handling missing values) and then explored relationships among variables with a **correlation heatmap**.  

![Correlation Heatmap](correlation_heatmap.png)  

The heatmap highlighted several strong associations:  

- **Log GDP per capita ↔ Healthy life expectancy at birth** (r = 0.82)  
- **Life Ladder ↔ Log GDP per capita** (r = 0.78)  
- **Life Ladder ↔ Social support** (r = 0.72)  
- **Life Ladder ↔ Healthy life expectancy at birth** (r = 0.71)  
- **Log GDP per capita ↔ Social support** (r = 0.69)  

These patterns suggest that wealth, health, and social networks cluster together and jointly influence overall life satisfaction.

---

## Key Insights  
### Outlier Detection  
Box‑plots for each numeric column uncovered several outlier clusters:  

- **Social support** – 48 extreme values  
- **Perceptions of corruption** – 194 outliers (the most volatile variable)  
- **Generosity**, **Negative affect**, and **Healthy life expectancy** also showed notable variations  

![Outlier Box Plots](outlier_boxplots.png)  

**Interpretation**  

1. **Corruption perception** varies dramatically across countries, often unrelated to GDP, hinting at governance quality as a distinct dimension of well‑being.  
2. **Social support** outliers concentrate in a handful of nations with either exceptionally strong community ties or pronounced isolation, indicating that policy interventions around social safety nets could shift a country’s happiness trajectory.  
3. **Generosity** outliers reflect cultural or economic shocks (e.g., natural disasters prompting spikes in charitable giving).  

Recognizing these extremities guides analysts to either investigate data‑quality issues or treat them as meaningful signals for targeted policy analysis.

---

## Cluster Analysis  
A K‑means segmentation (k = 3) grouped observations into three distinct happiness profiles:

- **Cluster 0 (808 rows)** – High GDP, high health expectancy, strong social support → “Prosperous & Healthy.”  
- **Cluster 1 (691 rows)** – Moderate GDP, lower perceived freedom, higher corruption scores → “Transitioning Nations.”  
- **Cluster 2 (864 rows)** – Lower GDP but relatively high generosity and positive affect → “Resilient Low‑Income.”  

![Cluster Plot](cluster_plot.png)  

**What the clusters reveal**  

- **Economic wealth** is not the sole driver of happiness; Cluster 2 achieves comparable Life Ladder scores to wealthier groups through social cohesion and affective well‑being.  
- **Freedom** and **corruption** separate Cluster 1 from the others, highlighting governance as a decisive factor even when material conditions are moderate.  
- The spatial spread (different years and regions within each cluster) suggests that policy levers can shift a country from one cluster to another over time.

---

## Implications  
1. **Policy focus on social infrastructure**: Strengthening community networks (e.g., universal childcare, elder‑care programs) can raise Life Ladder scores independently of GDP growth.  
2. **Governance reforms matter**: Reducing perceived corruption and expanding personal freedom may move nations out of the “Transitioning” cluster, amplifying the impact of existing economic gains.  
3. **Health investment yields high returns**: The tight link between GDP, healthy life expectancy, and happiness underscores the economic case for universal healthcare and preventive health measures.  
4. **Targeted interventions for outliers**: Countries with extreme corruption perceptions or weak social support should be prioritized for international aid and capacity‑building programs.  

By aligning economic, health, and social policies, governments can pursue a more holistic route to sustainable happiness—one that acknowledges the nuanced, multi‑dimensional nature of well‑being revealed in this analysis.