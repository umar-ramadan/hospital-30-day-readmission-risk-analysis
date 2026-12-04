# Hospital 30-Day Readmission Risk Analysis

**Healthcare Data Analytics Project | Python, Data Cleaning, Statistical Analysis & Machine Learning**

> **Disclaimer:** This project uses a synthetic, fictional dataset of 500,000 hospital patient records generated with Claude AI for analytical demonstration. The findings describe patterns within this dataset only—they do not show real-world clinical effects, establish causation, provide clinical evidence, or constitute medical advice.

---

## 1. Project Overview & Business Problem

Hospitals aim to reduce 30-day readmissions because unplanned returns increase healthcare costs, occupy scarce inpatient beds, add to clinical staff workload, and often indicate gaps in discharge planning or post-discharge follow-up.

Using a synthetic dataset of **500,000 hospital patient records**, this project answers two core questions:
1. **Risk Factor Identification:** Which patient and hospital-stay characteristics are associated with 30-day readmission, and how large are the practical differences?
2. **Predictive Feasibility:** How accurately can all 13 clinical and demographic factors together predict whether an individual patient will be readmitted?

**Tools & Libraries:** Python 3, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Jupyter Notebook

---

## 2. Project Files

* [View Full Project Report (PDF)](Readmission_Risk_Analysis_Report.pdf)
* [View Dirty (Raw) Dataset (ZIP)](Dirty_Readmission_Risk_Analysis_Dataset.zip) 
* [View Cleaned Dataset (ZIP)](Cleaned_Readmission_Risk_Analysis_Dataset.zip) 
* [View Analysis Notebook (ipynb)](Readmission_Risk_Analysis_Code.ipynb)
 


## 3. Key Findings

### Statistical Associations (Univariate Analysis)
Overall, **145,413 patients (29.08%)** were readmitted within 30 days. Because the sample size is very large ($N = 500,000$), even negligible differences achieve statistical significance ($p < 0.001$). Effect sizes (Cohen's $d$ and Cramér's $V$) were therefore evaluated alongside $p$-values:

| Variable | Mean (Not Readmitted) | Mean (Readmitted) | Effect Size (Cohen's $d$) | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Age (years)** | 66.53 | 69.59 | **0.214** | Small effect (strongest factor) |
| **Previous admissions** | 1.16 | 1.30 | **0.130** | Very small effect |
| **Comorbidity count** | 2.44 | 2.64 | **0.126** | Very small effect |
| **Length of stay (days)** | 5.20 | 5.93 | **0.123** | Very small effect |
| **Number of medications** | 9.99 | 10.02 | **0.011** | Negligible (significant due to sample size) |
| **Haemoglobin (g/dL)** | 12.50 | 12.49 | **-0.004** | Not significant ($p = 0.180$) |
| **Creatinine (mg/dL)** | 1.0127 | 1.0123 | **-0.001** | Not significant ($p = 0.845$) |
<img width="1401" height="581" alt="effect_sizes_Chart_for_Readmission_Risk_Analysis" src="https://github.com/user-attachments/assets/24f1c64d-4e6d-43da-b129-c762d3b8f4fc" />


* **Categorical Factors:** Primary diagnosis ($V = 0.052$), discharge disposition ($V = 0.030$), and admission type ($V = 0.018$) were statistically associated with readmission, though all associations were weak or negligible. Gender ($p = 0.606$), race ($p = 0.132$), and insurance type ($p = 0.543$) showed no significant association.
* **High-Risk Subgroups:**
  * **Age:** Readmission rose steadily from **18.34%** (ages 18–24) to **31.83%** (ages 65+).
  * **Utilisation & Complexity:** Rates climbed from **26.3%** (0 prior admissions) to **39.4%** (5+ prior admissions), and from **25.2%** (0 comorbidities) to **37.6%** (7+ comorbidities).
  * **Clinical Pathways:** COPD (**32.48%**), sepsis (**32.38%**), acute myocardial infarction (**32.31%**), and heart failure (**32.06%**) had the highest readmission rates compared to ~27% for all other diagnoses. Patients discharged **Against Medical Advice** had the highest discharge-route readmission rate (**34.97%**).

### Predictive Performance (Multivariable Logistic Regression)
A class-balanced Binary Logistic Regression model trained on 400,000 patients (42 encoded features) and evaluated on 100,000 unseen test patients achieved:

| Metric | Test Set Result | Benchmark / Context |
| :--- | :---: | :--- |
| **ROC-AUC** | **0.593** | Only slightly above random chance (0.500) |
| **Recall (Readmitted)** | **55.0%** | Captures just over half of actual readmissions |
| **Precision (Readmitted)** | **34.9%** | Modest lift over the 29.1% baseline readmission rate |
| **F1-Score (Readmitted)** | **0.427** | Reflects trade-off between recall and false positives |
| **Accuracy** | **57.0%** | A naive majority-class baseline ("Not Readmitted") scores 70.9% |
<img width="1246" height="1436" alt="Odd_Ratios_Chart_for_Readmission_Risk_Analysis" src="https://github.com/user-attachments/assets/f7674ffc-76b1-4721-94dd-4c592b4587c4" />


* **Adjusted Predictors:** Holding other variables constant, **age** remained the strongest predictor (OR **1.248** per 1 SD increase), followed by **previous admissions** (OR **1.139**), **comorbidity count** (OR **1.134**), and **length of stay** (OR **1.123**).
* **Core Takeaway:** Identifying variables that are statistically associated with readmission at the population level does not mean those same variables can reliably predict an individual patient's outcome.

---

## 4. Illustrative Recommendations & Next Steps

### Operational Recommendations (Illustrative)
* **Prioritise Older Adults (65+):** Focus transitional care and post-discharge follow-up resources on older inpatient cohorts.
* **Case Management Triggers:** Flag patients with **2+ prior admissions** or high comorbidity burdens for intensive care coordination.
* **Diagnosis-Specific Discharge Pathways:** Build targeted discharge protocols for **COPD, sepsis, acute MI, and heart failure**.
* **High-Risk Discharge Handovers:** Strengthen follow-up workflows for patients leaving **Against Medical Advice** or transferring to **Skilled Nursing Facilities**.
* **Avoid Over-Reliance on Weak Predictors:** Do not deploy the standalone logistic regression model for individual patient triage, and avoid stratifying support by non-predictive variables (gender, race, insurance, haemoglobin, creatinine).

### Technical Next Steps
1. **Statistical Inference in Modelling:** Re-fit the logistic regression using `statsmodels` to obtain adjusted $p$-values and 95% confidence intervals alongside odds ratios.
2. **Non-Parametric & Post-Hoc Testing:** Run a Mann-Whitney $U$ test for heavily skewed length of stay (skewness 7.51) and pairwise post-hoc tests across diagnoses and discharge routes.
3. **Non-Linear Models & Validation:** Benchmark tree-based ensembles (Random Forest, Gradient Boosting), tune classification thresholds, and apply $k$-fold cross-validation.
4. **Real-World Validation:** Validate the pipeline on multi-centre clinical records (including Nigerian teaching hospitals) enriched with lab trends, medication adherence, and outpatient follow-up data.

---

## 5. Methodology & Reproducibility

<details>
<summary><strong>Click to expand Data Cleaning, Imputation & Modelling Details</strong></summary>

### Data Cleaning Pipeline
The raw dataset (`500,000 rows × 15 columns`) underwent a logged, non-destructive cleaning workflow:
* **Schema & Labels:** Renamed `Comorbidity_index` → `Comorbidity_Count` and corrected `Creatinine` unit label from `g/dL` to `mg/dL`. Removed the uninformative `Patient_ID` placeholder column and engineered an`Age_Group` feature.
* **Duplicates & Outliers:** Confirmed **0 duplicate rows**. Flagged **72,792 statistical outliers** across all 7 numerical variables using the $1.5 \times \text{IQR}$ rule and retained all of them as plausible clinical extremes.
* **Data Anomalies:** Documented **9,936 `"Expired"` patients** who had a recorded readmission outcome (2,883 marked readmitted); retained records due to missing data-dictionary definitions and noted as a limitation.
* **Missing Data Handling (184,715 total missing cells; 0 records dropped):**

| Variable | Missing % | Imputation / Handling Method |
| :--- | :---: | :--- |
| **Age** | 5.99% | Mean imputation (`67.42 years`) |
| **Haemoglobin** | 11.98% | Mean imputation (`12.50 g/dL`) |
| **Creatinine** | 9.97% | Median imputation (`0.90 mg/dL`, right-skewed) |
| **Gender, Race, Insurance** | 4.02%, 2.94%, 2.03% | Explicitly categorised as `"Unknown"` |

### Statistical & Machine Learning Setup
* **Univariate Testing ($\alpha = 0.05$):** Chi-square tests of independence with Cramér's $V$ for categorical variables; Welch's two-sample $t$-tests (unequal variances) with pooled Cohen's $d$ for numerical variables.
* **Preprocessing & Split:** Stratified 80:20 train-test split (`400,000` train / `100,000` test, `random_state=42`). Categorical variables were dummy-encoded (`drop_first=True`, yielding 42 features), and numerical features were standardised using `StandardScaler` fit exclusively on the training set.
* **Algorithm:** `LogisticRegression(class_weight="balanced", max_iter=2000)`.
---

## 6. Limitations

* **Synthetic Data Generation:** Patterns reflect the AI data generator rather than real patient physiology or hospital operations.
* **Imputation Artifacts:** Mean imputation placed all 29,965 missing age records into the `65+` cohort and concentrated imputed haemoglobin/creatinine values at distribution centres, potentially attenuating true variance.
* **Unresolved Disposition Anomaly:** Retaining the 9,936 `"Expired"` records with readmission outcomes introduces noise into discharge-disposition estimates.
* **Distributional Skew & Multiple Testing:** Length of stay is heavily right-skewed (skewness 7.51), and 14 univariate hypothesis tests were performed without Bonferroni/FDR adjustment.

---  

---

**Author:** Nrs Umar Ramadan — Healthcare / Clinical Data Analyst | Registered Nurse  
**Connect:** [LinkedIn](https://www.linkedin.com/in/umar-ramadan-b11a1a445) | [Email](mailto:umarramadan206@gmail.com)





