# Predicting Stock Outperformance from Public Financial Statement Data

DS 4021 Final Project, Fall 2026

**Group:** Audrey Stelle, Claire Newsom, Jonathan Lee

## Research question

Using the financial indicators that U.S. public companies report in their annual 10-K filings, can machine learning models predict which stocks will outperform the median stock over the following year, and which indicators matter most for these predictions?

## Repository contents

This repository has everything for our final project: the data, one notebook for each part of the analysis, the saved results and the final report.

### Section 1: Software and platform

- **Python:** 3.13
- **Notebooks:** Jupyter notebooks (`.ipynb`), run in JupyterLab or VS Code
- **Operating systems:** macOS (our laptops) and Linux
- **Packages:** install them all with `pip install -r requirements.txt`

| Package | Version | What we use it for |
|---|---|---|
| pandas | 3.1.2 | Loading and cleaning the data |
| numpy | 2.4.6 | Arrays and math |
| scikit-learn | 1.9.1 | Preprocessing pipelines, cross-validation, ElasticNet logistic regression, SVM, Random Forest, Gradient Boosting and metrics |
| matplotlib | 3.11.2 | Figures |
| seaborn | 0.13 or newer | Figures in the descriptive analysis |
| PyTorch (`torch`) | 2.15.0 | Neural network |
| scipy | 1.17.1 | Used by scikit-learn |
| jupyter | 1.0 or newer | Running the notebooks |

### Section 2: Map of the repository

```
ds4021-stock-prediction-/
├── README.md                              this file
├── final_report.pdf                       final report, 1 to 2 pages
├── load_data.py                           loads the data and builds the Beat Median target
├── requirements.txt                       Python packages and versions
├── Data/
│   ├── README.md                          columns and notes about the data
│   ├── training_set/                      2014 to 2017, used for exploring, cross-validation and tuning
│   │   ├── 2014_Financial_Data.csv
│   │   ├── 2015_Financial_Data.csv
│   │   ├── 2016_Financial_Data.csv
│   │   └── 2017_Financial_Data.csv
│   └── reporting_set/                     2018, only used in the final reporting-set evaluation
│       └── 2018_Financial_Data.csv
├── NOTEBOOKS/
│   ├── descriptive_analysis.ipynb         summary statistics and exploratory figures of the training set
│   ├── student1_elasticnet_svm.ipynb      Student 1: ElasticNet logistic regression and SVM
│   ├── student2_ensemble_models.ipynb     Student 2: Random Forest and Gradient Boosting
│   ├── student3_nn_model.ipynb            Student 3: neural network in PyTorch
│   └── final_reporting.ipynb              compares the five models, fits the best one (RBF SVM) on 2014 to 2017 and tests it on 2018
└── OUTPUT/
    ├── student1_cv_by_year.csv            Student 1 metrics for each validation year
    ├── student1_cv_results.csv            Student 1 mean metrics and best hyperparameters
    ├── student2_ensemble_cv_by_year.csv   Student 2 metrics for each validation year
    ├── student2_ensemble_cv_results.csv   Student 2 mean metrics and best hyperparameters
    ├── student3_nn_cv_by_year.csv         Student 3 metrics for each validation year
    ├── student3_nn_cv_results.csv         Student 3 mean metrics and best hyperparameters
    ├── descriptive_summary_statistics.csv summary statistics of key indicators
    ├── descriptive_market_by_year.png     share of stocks that went up and price changes by year
    ├── descriptive_missing_values.png     missing values per indicator
    ├── descriptive_sectors.png            company-years and share that beat the median by sector
    ├── descriptive_indicators_vs_target.png  share that beat the median by fifth of three indicators
    ├── descriptive_correlations.png       Spearman correlations between some indicators
    ├── final_cv_model_comparison.csv      cross-validated results of all five models
    ├── final_cv_comparison.png            figure comparing the five models
    ├── final_reporting_results.csv        selected model's metrics on the 2018 reporting set
    ├── final_reporting_confusion_roc.png  confusion matrix and ROC curve on the 2018 reporting set
    ├── final_reporting_score_groups.png   share of 2018 stocks that beat the median, by model score
    └── svm_reporting_predictions.csv      the selected model's prediction for each 2018 stock
```

### Section 3: Group member responsibilities

| Group member | Assignment | Models | Notebook |
|---|---|---|---|
| Jonathan Lee | Student 1 | Penalized linear model (logistic regression with an ElasticNet penalty) and Support Vector Machine (RBF kernel) | `NOTEBOOKS/student1_elasticnet_svm.ipynb` |
| Audrey Stelle | Student 2 | Random Forest (bagging) and Gradient Boosting (boosting) | `NOTEBOOKS/student2_ensemble_models.ipynb` |
| Claire Newsom | Student 3 | Neural network in PyTorch | `NOTEBOOKS/student3_nn_model.ipynb` |

All three of us share the group parts: the descriptive analysis, the final reporting-set evaluation and the final report.

## Data

We use the [200+ Financial Indicators of US Stocks (2014-2018)](https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks-20142018) dataset from Kaggle by Nicolas Carbone. There is one file per year. Each row is a U.S. listed company with 221 financial indicators from its 10-K filing for that year, its sector, its stock price change over the following year (`PRICE VAR [%]`) and `Class` (1 if that price change was zero or positive, 0 if it was negative).

| Folder | Years | Rows | Use |
|---|---|---|---|
| `Data/training_set/` | 2014 to 2017 | 17,685 | Everything: exploring, cleaning, cross-validation and tuning |
| `Data/reporting_set/` | 2018 | 4,392 (19.9%) | **Only used once, in the final reporting-set evaluation** |

The reporting set is the most recent year instead of a random 20%. Stocks in the same year move together with the market, so a random split would let the models learn from the same year they are tested on. Holding out the last year means the final test is on a year the models have never seen, like in real investing.

The CSV files are exact copies of the original Kaggle files. See `Data/README.md` for the columns and a few things to know about the data.

## How to run

1. Install the packages with `pip install -r requirements.txt`.
2. Open a notebook from the `NOTEBOOKS/` folder and run all cells from top to bottom. The notebooks find `load_data.py` and the data with paths relative to that folder.
3. Tables of results are saved to `OUTPUT/`.

## Loading the data

```python
import sys
sys.path.append("..")  # from a notebook in NOTEBOOKS/, load_data.py is one folder up
from load_data import load_training_set

train = load_training_set()  # 17,685 rows, the four training years stacked
```

`load_training_set()` adds a `Year` column, renames each year's price change column to `Next Year Price Var [%]`, and adds `Beat Median` (1 if the stock's next-year price change was above the median stock that year). `Beat Median` is the target for our research question. `load_reporting_set()` loads the 2018 file the same way and is only used in the final reporting-set evaluation.
