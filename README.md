# Hospital Financial Characteristics, Care Capacity and Excess Readmissions under HRRP

Data and code for the thesis *Hospital Financial Characteristics, Care Capacity and Excess Readmissions under the Hospital Readmissions Reduction Program: A Machine Learning and Quasi-Experimental Analysis*.

Author: Jobaer Ahmed, Department of Software Engineering, Daffodil International University (DIU), Dhaka.
Supervisor: Mr. Khalid Been Badruzzaman Biplob, Lecturer.

## Quick start
1. Open `notebooks/analysis_notebook_single_file.ipynb` in Google Colab or Kaggle.
2. Upload `data/readmission_finance_dataset.csv` and `data/readmission_panel_dataset.csv`.
3. Run all (about 75 minutes; set `FAST=True` for a quick check).

## Contents
- `data/` analytic datasets (two cross-sectional waves; nine-cycle hospital panel) and the data dictionary
- `notebooks/` single-file notebook that reproduces the tables and figures
- `scripts/` full pipeline: download (Colab), dataset construction, models, robustness, threats to validity, figures
- `paper/` journal manuscript (prepared for submission, not yet published) and supplement

## Sources (all public)
CMS HRRP supplemental files; CMS Hospital General Information; Medicare cost reports (HCRIS, via NBER and CMS); IPPS impact files (NBER and CMS); CDC/ATSDR Social Vulnerability Index 2022; KFF Medicaid expansion dates.

## Requirements
`pip install pandas numpy scikit-learn xgboost shap interpret statsmodels pyfixest matplotlib`

## Note
Results are associations in observational data, not causal effects.

## License
Code: MIT. Data: derived from US government public-domain sources.
