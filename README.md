# Bank Marketing Subscription Prediction

An end-to-end machine learning project exploring whether client and campaign information can help identify customers likely to subscribe to a bank term deposit. The target column is `y` (`yes` or `no`).

## Project workflow

The project follows the main stages of a machine learning lifecycle:

1. Define the prediction problem and collect the data.
2. Check data shape, types, missing values, duplicates, category values, and target balance.
3. Explore customer and campaign features with summary statistics and visualizations.
4. Prepare numeric and categorical features in scikit-learn pipelines.
5. Compare classification models using stratified cross-validation.
6. Select a probability threshold on validation data and report final metrics on a separate holdout set.

## Repository contents

```text
notebook/data/
├── 1. EDA Bank Marketing .ipynb
├── 2. Model training .ipynb
└── bank-full.csv
```

The dataset contains 45,211 records. It was obtained through Janio Bachmann's [Bank Marketing Campaign Kaggle notebook](https://www.kaggle.com/code/janiobachmann/bank-marketing-campaign-opening-a-term-deposit).

## Run the notebooks

From the repository root, create and activate a virtual environment, then install the project requirements:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt jupyter
```

Launch Jupyter from the repository root:

```bash
jupyter notebook
```

Open the notebooks in `notebook/data/` and run their cells in order. The data-loading cells check a few common working directories; keep `bank-full.csv` in `notebook/data/`.

## Exploratory analysis

The EDA notebook reviews the dataset structure and quality, target class balance, numeric distributions, and subscription rates across customer and campaign categories. It treats `unknown` as a recorded category unless there is domain evidence to interpret it as missing.

## Model training

The training notebook compares these classifiers:

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Extra Trees

Numeric features are imputed and scaled; categorical features are imputed and one-hot encoded. These transformations are part of each model pipeline so they are learned from training folds only.

The target is imbalanced, so models are ranked by mean cross-validated **average precision**. ROC-AUC, precision, recall, and F1 are also reported. The notebook uses stratified splits, chooses an example threshold on validation data to target at least 70% recall, and reserves the holdout set for final evaluation. The 70% target is illustrative and should be adjusted to campaign capacity and contact costs.

The `duration` feature is excluded from pre-call targeting because it describes the length of the current call and is only known after that call. Including it would answer a different, retrospective question and could produce misleadingly optimistic results for campaign selection.

## Scope and limitations

This is an exploratory predictive project using observational campaign data. Associations do not establish that a customer characteristic or marketing contact caused a subscription. Random splits estimate performance on a similar mix of records; validation on a later campaign or time period would provide a stronger test of future performance. Model selection and threshold choice should also reflect the bank's outreach costs and business constraints.
