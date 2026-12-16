# Fair Price Shop Demand Analysis and High-Load Shop Prediction - Telangana PDS (2018)

**Course:** Data Science (M23BCA503) | V Semester CSE (AI) | Maharaja Institute of Technology Mysore | AY 2026-2027
**Team:** Team_XX - *(add team number, member names and USNs here)*

## Problem statement
Fair price shops (ration shops) in Telangana differ greatly in size. This project cleans the monthly shop-level ration-card data, analyses how shop load is distributed across districts and schemes, and builds classifiers that (A) forecast which shops will be high-load (top 25% by ration cards) next month and (B) identify high-load shops from beneficiary composition alone. District grouping with K-Means is included as an optional unsupervised task.

## Dataset
* **Name:** Fair Price Shop Card Status - Telangana State Civil Supplies
* **Source:** https://aikosh.indiaai.gov.in/home/datasets/details/telangana_state_civil_supplies_fair_price_shop_card_status.html (AIKosh, Open Government License, India)
* **Size:** 185,805 rows x 28 columns, 17,096 shops, 31 districts, months 1-12 of 2018
* Raw file is kept unchanged in `01_Dataset/raw_dataset.csv`; the cleaned file is `01_Dataset/cleaned_dataset.csv`.

## Folder structure
```
01_Dataset/            raw_dataset.csv, cleaned_dataset.csv, dataset_source.txt
02_Jupyter_Notebooks/  01 ... 08 notebooks (one per Data Science task, with code, outputs, explanations)
03_Source_Code/        data_preprocessing.py, visualization.py, model_training.py
04_Visualizations/     histograms, boxplots, scatterplots, correlation heatmap and other figures
05_Model_Results/      evaluation_metrics.csv, model_results.txt, saved models, district clusters
06_Project_Report/     Mini_Project_Report.docx / .pdf
07_Presentation/       Mini_Project_Presentation.pptx
```

## How to run
```
pip install -r requirements.txt
cd 02_Jupyter_Notebooks
jupyter notebook
```
Run the notebooks **in order, 01 to 08, using Run All** in each. Notebook 02 creates `cleaned_dataset.csv`; notebook 06 creates the model files used by notebook 07 (about 2 minutes). Optional command-line check: `cd 03_Source_Code && python data_preprocessing.py && python model_training.py`.

## Headline results (held-out test months)
| Experiment | Best model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| A: next-month high-load | Random Forest | 0.996 | 0.9995 | 0.983 | 0.991 |
| A baseline (same as this month) | rule | 0.996 | 0.9995 | 0.983 | 0.991 |
| B: composition only | Gradient Boosting | 0.814 | 0.787 | 0.333 | 0.468 |

Experiment A is easy because shop sizes barely change month to month (a simple rule scores the same); Experiment B is the harder and more informative test. Results are reported as obtained, not tuned toward a target score.
