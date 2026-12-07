# Hospital 30-Day Readmission Risk Analysis Using Python

**Healthcare Data Analytics Project | Python, Data Cleaning, Statistical Analysis & Machine Learning**

> **Disclaimer:** This project uses a synthetic, fictional dataset of 500,000 hospital patient records generated with Claude AI for analytical demonstration. The findings describe patterns within this dataset only—they do not show real-world clinical effects, establish causation, provide clinical evidence, or constitute medical advice.

---

## 1. Project Overview & Business Problem

Hospitals aim to reduce 30-day readmissions because unplanned returns increase healthcare costs, occupy scarce inpatient beds, add to clinical staff workload, and often indicate gaps in discharge planning, care coordination or post-discharge follow-up.

Using a synthetic dataset of **500,000 hospital patient records**, this project answers two core questions:
1. **Objective 1 – Risk Factor Identification:** Which patient and hospital-stay characteristics are associated with 30-day readmission, and how large are the practical differences?
2. **Objective 2 – Predictive Feasibility:** How well can all 13 clinical and demographic factors together predict which patients will be readmitted, and which factors matter most once the others are taken into account?

**Tools & Libraries:** Python 3, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Jupyter Notebook (the PDF report was built with ReportLab)

---

## 2. Project Files

| File | Description |
| :--- | :--- |
| [Dirty_Readmission_Risk_Analysis_Dataset.zip](Dirty_Readmission_Risk_Analysis_Dataset.zip) | **Dirty dataset** (ZIP containing `Dirty_Readmission_Risk_Analysis_Dataset.csv`): 500,000 rows × 15 columns, with missing values and other problems built in so that data cleaning could be shown. |
| [Cleaned_Readmission_Risk_Analysis_Dataset.zip](Cleaned_Readmission_Risk_Analysis_Dataset.zip) | **Cleaned dataset** (ZIP containing `Cleaned_Readmission_Risk_Analysis_Dataset.csv`): 500,000 rows × 15 columns, 0 missing values, saved at the end of the notebook. The `Readmitted_30_Days` outcome is stored as 1 (Yes) / 0 (No) because it was converted for the logistic regression before the file was saved. |
| [Readmission_Risk_Analysis_Code.ipynb](Readmission_Risk_Analysis_Code.ipynb) | **Analysis code:** the Jupyter Notebook with the full cleaning, statistical testing and modelling workflow. |
| [Readmission_Risk_Analysis_Report.pdf](Readmission_Risk_Analysis_Report.pdf) | **Full project report** (36 pages) covering the cleaning log, all 14 association tests, the logistic regression, limitations, recommendations and next steps. |

---

## 3. Key Findings

### Statistical Associations (Each Factor vs. 30-Day Readmission)
Overall, **145,413 patients (29.08%)** were readmitted within 30 days. Fourteen tests were run (7 chi-square tests for categorical factors and 7 Welch t-tests for numerical factors). **Eight of the 13 factors were statistically significant**: age, admission type, length of stay, primary diagnosis, previous admissions, number of medications, comorbidity count and discharge disposition. Because the sample size is very large ($N = 500,000$), even negligible differences achieve statistical significance ($p < 0.001$), so effect sizes (Cohen's $d$ and Cramér's $V$) were evaluated alongside $p$-values:

| Variable | Mean (Not Readmitted) | Mean (Readmitted) | Effect Size (Cohen's $d$) | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Age (years)** | 66.53 | 69.59 | **0.214** | Small effect (strongest factor) |
| **Previous admissions** | 1.16 | 1.30 | **0.130** | Very small effect |
| **Comorbidity count** | 2.44 | 2.64 | **0.126** | Very small effect |
| **Length of stay (days)** | 5.20 | 5.93 | **0.123** | Very small effect |
| **Number of medications** | 9.99 | 10.02 | **0.011** | Negligible (significant only because of the very large sample) |
| **Haemoglobin (g/dL)** | 12.50 | 12.49 | **-0.004** | Negligible, not significant ($p = 0.180$) |
| **Creatinine (mg/dL)** | 1.0127 | 1.0123 | **-0.001** | Negligible, not significant ($p = 0.845$) |

<img width="1401" height="581" alt="effect_sizes_Chart_for_Readmission_Risk_Analysis" src="https://github.com/user-attachments/assets/24f1c64d-4e6d-43da-b129-c762d3b8f4fc" />

* **Categorical Factors:** Age group ($V = 0.079$), primary diagnosis ($V = 0.052$) and discharge disposition ($V = 0.030$) showed weak associations, and admission type ($V = 0.018$) was negligible. Gender ($p = 0.606$), race ($p = 0.132$) and insurance type ($p = 0.543$) showed no significant association.
* **High-Risk Subgroups:**
  * **Age:** Readmission rose steadily from **18.34%** (ages 18–24) to **31.83%** (ages 65+).
  * **Utilisation & Complexity:** Rates climbed from **26.3%** (0 prior admissions) to **39.4%** (5+ prior admissions), and from **25.2%** (0 comorbidities) to **37.6%** (7+ comorbidities).
  * **Clinical Pathways:** COPD (**32.48%**), sepsis (**32.38%**), acute myocardial infarction (**32.31%**) and heart failure (**32.06%**) had the highest readmission rates compared to about 27% for the other eleven diagnoses.
  * **Discharge Route:** Patients discharged **Against Medical Advice** had the highest rate (**34.97%**), followed by **Skilled Nursing Facility** discharges (**30.18%**).

### Predictive Performance (Multivariable Logistic Regression)
A class-balanced logistic regression model using all 13 factors was trained on 400,000 patients (42 predictor columns) and evaluated on 100,000 unseen test patients:

| Metric | Test Set Result | Benchmark / Context |
| :--- | :---: | :--- |
| **ROC-AUC** | **0.5929** | Only slightly above random chance (0.50) |
| **Recall (Readmitted)** | **54.95%** | Captures just over half of actual readmissions |
| **Precision (Readmitted)** | **34.86%** | Modest lift over the 29.08% baseline readmission rate |
| **F1-Score (Readmitted)** | **0.4266** | Reflects the trade-off between recall and false positives |
| **Accuracy** | **57.04%** | A naive "Not Readmitted" prediction for everyone scores 70.9% |

<img width="1246" height="1436" alt="Odd_Ratios_Chart_for_Readmission_Risk_Analysis" src="https://github.com/user-attachments/assets/f7674ffc-76b1-4721-94dd-4c592b4587c4" />

* **Adjusted Predictors:** Holding other variables constant, **age** remained the strongest predictor (OR **1.248** per 1 SD increase), followed by **previous admissions** (OR **1.139**), **comorbidity count** (OR **1.134**) and **length of stay** (OR **1.123**). Emergency admission (OR 1.091) and the four high-rate diagnoses added a little more; gender, race, insurance type, haemoglobin and creatinine added almost nothing.
* **Core Takeaway:** Identifying variables that are statistically associated with readmission at the population level does not mean those same variables can reliably predict an individual patient's outcome. About two out of three patients the model flagged were not readmitted.

---

## 4. Illustrative Recommendations & Next Steps

### Recommendations (Illustrative)
Because the data are synthetic, these are suggestions for further investigation and not established clinical guidance.

1. **Prioritise Older Adults (65+):** Focus discharge planning and post-discharge follow-up on older patients, since age had the strongest link in both the single-factor tests and the logistic regression.
2. **Case Management Triggers:** Flag patients with **2+ prior admissions** or several comorbidities for case management.
3. **Diagnosis-Specific Discharge Pathways:** Develop pathways for **COPD, sepsis, acute myocardial infarction and heart failure**.
4. **High-Risk Discharge Handovers:** Strengthen hand-over and early follow-up for patients discharged **Against Medical Advice** or to **Skilled Nursing Facilities**.
5. **Long Stays & Emergency Admissions:** Review discharge-readiness criteria for patients with long stays and keep monitoring emergency admissions, although both effects were small.
6. **Avoid Weak Predictors:** Do not use gender, race, insurance type, haemoglobin or creatinine to decide who receives extra support, and continue to monitor for fairness.
7. **No Standalone Model for Triage:** Do not use the logistic regression model alone to decide care for individual patients.
8. **Monitoring Dashboard:** Build a routine dashboard to monitor 30-day readmission rates by age group, diagnosis and discharge route.

### Technical Next Steps
1. **Statistical Inference in Modelling:** Re-fit the logistic regression with `statsmodels` to obtain adjusted $p$-values and 95% confidence intervals alongside odds ratios.
2. **Post-Hoc Comparisons:** Run pairwise post-hoc tests for primary diagnosis, discharge disposition and age group to show exactly which groups differ.
3. **Non-Parametric Test & Interactions:** Add a Mann-Whitney $U$ test for the heavily skewed length of stay (skewness 7.51) and test interaction effects such as age with comorbidity count.
4. **Non-Linear Models:** Benchmark tree-based ensembles (Random Forest, Gradient Boosting), tune the classification threshold and compare with the logistic regression.
5. **Cross-Validation:** Use $k$-fold cross-validation instead of a single train-test split to check that the results are stable.
6. **Dashboard:** Build an interactive Power BI or Excel dashboard for hospital administrators, including more variables such as laboratory results, medication adherence and follow-up attendance.
7. **Real-World Validation:** Validate the findings on real multi-centre hospital data, including Nigerian hospitals and teaching hospitals.

---

## 5. Methodology & Reproducibility

<details>
<summary><strong>Click to expand Data Cleaning, Imputation & Modelling Details</strong></summary>

### Data Cleaning Pipeline
The Dirty Readmission Risk Analysis Dataset (`500,000 rows × 15 columns`: 7 numerical and 8 text columns) went through a logged, non-destructive cleaning workflow that follows the order of the notebook. All 500,000 records were kept.

1. **Load & inspect:** Loaded `Dirty_Readmission_Risk_Analysis_Dataset.csv` and checked its size, structure and data types.
2. **Column names:** Renamed `Comorbidity_index` → `Comorbidity_Count` and corrected the creatinine unit label from `g/dL` to `mg/dL` (`Creatinine_mg_dl`).
3. **Duplicates:** Confirmed **0 duplicate rows**.
4. **Numerical & categorical checks:** No text entries in numerical columns. Stays of 100 days or more appeared in all 15 diagnoses, but no data-entry errors were confirmed, so values were retained. Removed the uninformative `Patient_ID` column, which contained only the placeholder text `"Patient_ID"` in every row.
5. **Missing values:** 184,715 missing cells across 6 variables (table below), imputed or labelled `"Unknown"`.
6. **Outliers:** Flagged **72,762 outlier values** across the 7 numerical variables using the $1.5 \times \text{IQR}$ rule and retained all of them as plausible extremes: creatinine 24,560; length of stay 22,162; haemoglobin 12,168; comorbidity count 7,071; number of medications 3,468; age 2,618; previous admissions 715.
7. **Transformation:** Created `Age_Group` with `pd.cut` (bins 17–24, 24–34, 34–44, 44–64, 64–100): 18–24 (927 patients), 25–34 (5,654), 35–44 (22,988), 45–64 (168,216) and 65+ (302,215). The original `Age` column was kept.
8. **Final verification:** 500,000 rows × 15 columns, 0 duplicates, 0 missing values (`Patient_ID` removed, `Age_Group` added). Saved as `Cleaned_Readmission_Risk_Analysis_Dataset.csv`.

* **Data Anomalies:** Documented **9,936 `"Expired"` patients** (1.99% of the data) who had a recorded readmission outcome (2,883 marked readmitted, 7,053 not readmitted). Records were retained because the dataset has no documentation defining this category, and the issue is noted as a limitation.

| Variable | Missing Values | Missing % | Imputation / Handling Method |
| :--- | :---: | :---: | :--- |
| **Age** | 29,965 | 5.99% | Mean imputation (`67.42 years`) |
| **Haemoglobin** | 59,912 | 11.98% | Mean imputation (`12.50 g/dL`) |
| **Creatinine** | 49,837 | 9.97% | Median imputation (`0.90 mg/dL`, right-skewed) |
| **Gender** | 20,117 | 4.02% | Labelled `"Unknown"` |
| **Race** | 14,716 | 2.94% | Labelled `"Unknown"` |
| **Insurance type** | 10,168 | 2.03% | Labelled `"Unknown"` |

### Statistical & Machine Learning Setup
* **Bivariate Testing ($\alpha = 0.05$):** Chi-square tests of independence with Cramér's $V$ for categorical variables (age group, gender, race, admission type, primary diagnosis, insurance type, discharge disposition); Welch's two-sample $t$-tests (unequal variances) with pooled Cohen's $d$ for numerical variables (age, length of stay, previous admissions, medications, comorbidity count, haemoglobin, creatinine). Effect-size guides: Cohen's $d$ below 0.05 negligible, 0.05–0.2 very small, 0.2–0.5 small; Cramér's $V$ below 0.02 negligible, 0.02–0.10 weak, 0.10–0.30 moderate.
* **Preprocessing & Split:** `Readmitted_30_Days` coded 1 = Yes, 0 = No. Stratified 80:20 train-test split (`400,000` train / `100,000` test, `random_state=42`). Categorical variables were dummy-encoded (`drop_first=True`, giving 42 predictor columns from 7 numerical and 6 categorical factors), and numerical features were standardised with `StandardScaler` fit exclusively on the training set, so each numerical odds ratio is per 1 standard deviation.
* **Reference Categories:** Gender: Female; Race: Asian; Admission type: Elective; Primary diagnosis: Acute Myocardial Infarction; Insurance type: Medicaid; Discharge disposition: Against Medical Advice.
* **Algorithm:** `LogisticRegression(class_weight="balanced", max_iter=2000)`, evaluated on the test set only with `classification_report` and `roc_auc_score`.

</details>

---

## 6. Limitations

* **Synthetic Data:** Patterns reflect the AI data generator rather than real patient physiology or hospital operations.
* **Association, Not Causation:** Each factor was first tested on its own, so overlapping effects were not separated. The logistic regression adjusts for the other factors but still shows association only.
* **Statistical vs. Practical Significance:** With 500,000 patients, even tiny differences are significant. The largest effects were small (largest Cramér's $V = 0.079$; largest Cohen's $d = 0.214$).
* **Imputation Artifacts:** Mean imputation placed all 29,965 missing age records into the 65+ group, and imputed haemoglobin and creatinine values sit at the centre of their distributions, which can reduce real differences between groups.
* **Unresolved Disposition Anomaly:** The 9,936 `"Expired"` records with readmission outcomes (2,883 labelled readmitted) do not make sense if the patients died in hospital, and may affect the discharge-disposition results.
* **Skewed Length of Stay:** Length of stay is heavily right-skewed (skewness 7.51) and only the Welch $t$-test was used; a rank-based test was not run.
* **Logistic Regression Constraints:** The scikit-learn model gives odds ratios but no $p$-values or confidence intervals, categorical odds ratios depend on the reference category, and balanced class weights mean predicted probabilities do not match the real readmission rate.
* **Limited Prediction:** The model showed limited predictive ability (AUC = 0.59), was tested on one hold-out sample from the same dataset, and only one model and one split were used.
* **Multiple Testing:** Fourteen tests were run with no Bonferroni/FDR correction, which matters little here because the main results have very small $p$-values.

---

**Author:** Nrs Umar Ramadan — Healthcare / Clinical Data Analyst | Registered Nurse  
**Connect:** [LinkedIn](https://www.linkedin.com/in/umar-ramadan-b11a1a445) | [Email](mailto:umarramadan206@gmail.com)
