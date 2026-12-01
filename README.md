# Titanic Survival Prediction

An end-to-end machine learning notebook for the Kaggle Titanic competition, exploring passenger survival patterns, engineering predictive features and comparing seven supervised classifiers with a hard-voting ensemble.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)

[View notebook](titanic-analysis-regression-model.ipynb) · [Open in Kaggle](https://www.kaggle.com/code/ashx010/titanic-data-analysis-and-model-deployment?scriptVersionId=136763568) · [Competition dataset](https://www.kaggle.com/competitions/titanic/data)

## Overview

The task is binary classification: predict the `Survived` label (0 or 1) using passenger attributes. The notebook covers exploratory data analysis (EDA), missing-value handling, feature engineering, model selection, hyperparameter tuning and submission generation.

## Machine learning workflow

```mermaid
flowchart LR
    A[Passenger CSV data] --> B[Exploratory analysis]
    B --> C[Feature engineering]
    C --> D[Encoding and scaling]
    D --> E[Model training and tuning]
    E --> F[Model comparison]
    F --> G[Hard-voting ensemble]
    G --> H[Submission CSV]
```

- **EDA:** Survival distributions, passenger class, sex, age, fare, family relationships and embarkation port; correlation and feature-importance plots.
- **Preprocessing:** Drop ticket, cabin and identifier columns; impute missing ages using passenger-title groups; handle missing fare and embarkation values.
- **Feature engineering:** Extract and consolidate name titles; create age and fare groups, family count and an alone indicator.
- **Training:** Encode categorical features, split labeled data 80/20 with random state 42, and standardize features using the training partition.
- **Optimization:** GridSearchCV and RandomizedSearchCV with accuracy scoring.
- **Prediction:** Compare individual classifiers and combine six of them using hard voting (LightGBM is not included in the ensemble).

## Model performance

Saved notebook results, rounded to two decimal places. Cross-validation uses the training partition; holdout accuracy uses the separate 20% split.

| Classifier | Best CV accuracy | Holdout accuracy |
| --- | ---: | ---: |
| Logistic regression | 79.91% | 81.01% |
| XGBoost | 83.29% | 82.12% |
| K-nearest neighbors | 81.46% | 80.45% |
| Decision tree | 82.16% | 81.01% |
| **Random forest** | **84.13%** | **82.68%** |
| LightGBM | 82.72% | 81.56% |
| CatBoost | 84.12% | 82.12% |

Random forest achieved the highest recorded individual-model holdout accuracy. The original project documentation reported an approximately 78% Kaggle score; that external score has not been independently verified. The final submission uses the hard-voting ensemble, not the random forest alone.

## Technology stack

| Area | Tools |
| --- | --- |
| Language and environment | Python 3.10.12, Jupyter, Kaggle |
| Data processing | pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | scikit-learn, XGBoost, LightGBM, CatBoost |
| Hyperparameter search | scikit-learn, SciPy |

## Dataset

The notebook expects the Kaggle Titanic competition files:

| File | Purpose |
| --- | --- |
| `train.csv` | 891 labeled passenger records |
| `test.csv` | 418 unlabeled records for prediction |
| `gender_submission.csv` | Submission-format template |

These files are not included in the repository. Download them from the [competition data page](https://www.kaggle.com/competitions/titanic/data).

## Run the project

### Kaggle

Open the linked notebook or import the repository notebook into Kaggle, attach the Titanic competition dataset and run the cells in order.

### Local environment

```bash
git clone https://github.com/yashxag/Titanic_Analysis_Model.git
cd Titanic_Analysis_Model
python -m venv .venv
```

Activate the virtual environment (`source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\activate` on Windows), then install the dependencies:

```bash
python -m pip install notebook pandas numpy matplotlib seaborn scikit-learn scipy xgboost lightgbm catboost
jupyter notebook titanic-analysis-regression-model.ipynb
```

Download the dataset and replace the Kaggle-specific CSV paths in the notebook with local paths before running all cells. The final submission cell generates `submission3.csv` with passenger IDs and predicted survival labels.

## Repository structure

```text
Titanic_Analysis_Model/
├── titanic-analysis-regression-model.ipynb  # Complete analysis and modeling workflow
└── README.md
```

## Limitations and reproducibility

- This is a notebook-based learning project, not a deployed prediction service.
- The notebook fits categorical encoders separately on training and competition-test data. A shared encoder fitted only on training data would prevent possible category-mapping inconsistencies.
- Some preprocessing occurs before the holdout split, and scaling is performed before cross-validation. Moving preprocessing into a fitted pipeline would improve evaluation isolation.
- Dependencies are not version-pinned; results may vary across library versions or stochastic training runs.
- The notebook's saved outputs were inspected for this documentation; the models were not retrained.

