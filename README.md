# MASHAD cardiovascular event prediction

This repository contains the analysis code for comparing seven representations of ten baseline predictors and nine classifiers in the Mashhad Stroke and Heart Atherosclerotic Disorder (MASHAD) cohort. It includes the primary nested cross-validation analysis and follow-up checks for model performance, calibration, and explainability.

The outcome is a recorded composite cardiovascular event during observed follow-up. The models were developed and evaluated internally. The Pooled Cohort Equations–inspired representation uses locally derived features and coefficients fitted in MASHAD. The analysis does not implement the published 10-year calculator.

## Setup

From the repository root, activate a Python environment and install the dependencies.

```sh
python -m pip install -r requirements.txt
python run_analysis.py --help
```

## Data access and input format

The study data are governed by the MASHAD cohort custodian. Use an authorized extract. Keep it outside the repository and preserve its original row order when reproducing archived splits.

The scripts expect `../data/basic_data.csv` relative to the repository root. For example, place `data/basic_data.csv` alongside the repository directory, inside the same parent folder. The CSV must contain one row per participant and these columns:

- `File.No` is a unique, nonmissing participant identifier.
- `age`, `sbp`, and `dbp` contain age in years and systolic and diastolic blood pressure in mmHg.
- `tchol`, `hdl`, and `ldl` contain total, HDL, and LDL cholesterol in mg/dL.
- `sex`, `smoking`, `diabetes`, and `htn_treatment` use the cohort's binary 0/1 coding for observed values. Consult the authorized codebook for the mapping and definitions.
- `total_CVD_event` is the nonmissing binary event indicator, with 1 denoting a recorded event and 0 denoting no recorded event.

## Reproduce the analyses

Run the primary analysis from the repository root using the default data location and settings. The main script creates `results/` and requires that it does not already exist. For a primary run in isolation, `--data` and `--output` accept alternate paths. The downstream scripts use the default paths.

```sh
python run_analysis.py
python clinical_revision.py
python clinical_precision_checks.py
python explain_catboost.py
python logistic_holdout_comparison.py
python linear_model_diagnostics.py
python expanded_development_comparison.py
```

The primary analysis uses an 80:20 stratified development and internal holdout split, with five outer and three inner folds in the development sample. The 63 configurations are evaluated on shared outer folds. The full run can take substantial time. For a reduced check of the primary pipeline, use `python run_analysis.py --smoke`. The smoke test writes to `smoke_results/` and uses fewer participants, folds, and tuning candidates. Reproduce the manuscript with the default full-run settings. The optional `--smote` and `--cutoff fixed` flags change the analysis.

## Scripts and outputs

- [`run_analysis.py`](run_analysis.py) generates the feature definitions, cohort summaries, nested comparison, holdout metrics, calibration, and primary SHAP outputs.
- [`clinical_revision.py`](clinical_revision.py) generates tertile, subgroup, calibration, and complete-case analyses.
- [`clinical_precision_checks.py`](clinical_precision_checks.py) updates grouped SHAP and also reproduces historical exploratory comparator checks.
- [`explain_catboost.py`](explain_catboost.py) generates exploratory CatBoost explanations. It requires a fresh `results/exploratory_catboost_ascvd/` directory path.
- [`logistic_holdout_comparison.py`](logistic_holdout_comparison.py) compares Original Basic and PCE-inspired logistic regression on the same holdout, exports the Original Basic equation, and computes grouped SHAP on the calibrated log-odds scale.
- [`linear_model_diagnostics.py`](linear_model_diagnostics.py) extracts archived SVM tuning results and runs independent linear-model diagnostics.
- [`expanded_development_comparison.py`](expanded_development_comparison.py) runs two repeats of nested validation for four model families using Original Basic predictors. This exploratory comparison excludes the holdout.

The results include participant-level predictions, split membership, and local explanation files. Keep generated outputs local unless the cohort custodian has approved their release. This source package contains no cohort records or generated analysis outputs.
