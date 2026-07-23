[README.md](https://github.com/user-attachments/files/30318554/README.md)
# Medicare-claims-cost-prediction# Medicare High-Cost Beneficiary Prediction

This repository builds a beneficiary-year panel from the CMS DE-SynPUF sample files and predicts whether a beneficiary will be high cost in the following year.

## Project goals

The workflow:

1. Loads annual beneficiary summary files for 2008–2010.
2. Cleans demographic and chronic-condition variables.
3. Aggregates inpatient, outpatient, and carrier claims by beneficiary and year.
4. Creates annual total spending and a high-cost indicator.
5. Shifts outcomes forward one year to create `t+1` prediction targets.
6. Splits beneficiaries into training and test sets with no beneficiary overlap.
7. Fits:
   - Linear regression for next-year spending
   - Logistic regression for next-year high-cost status
   - XGBoost classification
   - Optional randomized hyperparameter tuning

## Repository structure

```text
medicare_high_cost_prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── config.example.json
├── data/
│   ├── README.md
│   ├── raw/
│   └── processed/
├── outputs/
└── src/
    └── insurance_claim_pipeline.py
```

## Data

This project expects CMS DE-SynPUF Sample 1 files. The raw CMS files are not included in this repository.

Expected default filenames are listed in `config.example.json`.

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Copy the example configuration:

```bash
cp config.example.json config.json
```

Edit `config.json` if your filenames or data directory differ.

## Run

Run the full workflow:

```bash
python src/insurance_claim_pipeline.py --config config.json
```

Run without hyperparameter tuning:

```bash
python src/insurance_claim_pipeline.py --config config.json --skip-tuning
```

The script writes:

- `data/processed/beneficiary_year_panel.csv`
- `data/processed/model_data.csv`
- `outputs/model_metrics.json`

## Important modeling details

- Dates are parsed with `%Y%m%d`.
- Negative inpatient and outpatient payment amounts are excluded.
- Carrier line payments are summed across lines 1–13.
- The high-cost threshold is calculated separately within each year at the 90th percentile.
- The prediction target is shifted to the next observed year for each beneficiary.
- The train/test split is grouped by `DESYNPUF_ID`, preventing the same beneficiary from appearing in both sets.

## Results

This pipeline has been run end-to-end on the full CMS DE-SynPUF Sample 1 dataset (2008–2010). Key results:

Tuned XGBoost classifier: AUC 0.78, recall 0.75 for next-year high-cost beneficiary prediction
Tuned XGBoost regressor: RMSE $6,493, R² 0.20 for next-year spending prediction

## Notes

Raw CMS source files are not bundled with this repository due to size and CMS distribution terms — see the Data section above for the download link. Running the pipeline requires downloading the CMS DE-SynPUF Sample 1 files separately.
