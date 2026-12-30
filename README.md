# Estimating daily PM2.5 from weather

This regression study estimates **daily PM2.5 concentration** from eight weather measurements. It compares linear regression, regularized models, nearest neighbors, decision trees, random forests and XGBoost on the same prediction task.

[Project report](final.pdf) · [Feature analysis](feature-engineering.ipynb) · [XGBoost experiment](xgboost-regressor.ipynb) · [Related AQI classification study](https://github.com/AdwaiT-ctrl/aqi-project-portfolio)

## Explore the experiments

| Question | Notebook |
| --- | --- |
| How are missing values and weather columns handled? | [Feature preparation](feature-engineering.ipynb) |
| How well does a linear relationship fit? | [Linear regression](linear-regression.ipynb) and [Ridge and Lasso](ridge-lasso-regression.ipynb) |
| Can similar weather days predict similar concentrations? | [Nearest neighbors](knn-regressor.ipynb) |
| What changes when models learn nonlinear interactions? | [Decision trees](decision-tree-regressor.ipynb), [random forests](random-forest-regressor.ipynb) and [XGBoost](xgboost-regressor.ipynb) |

![Decision tree after tuning](d-tree-optimized.png)

## Data path

[Weather collection](web_scrapper.py) → [hourly PM2.5 aggregation](aqi_preprocessing.py) → [combined observations](main-aqi.py) → feature preparation → model comparison.

The notebooks expect one row per day and eight weather features. `T`, `TM` and `Tm` capture mean, maximum and minimum temperatures. `H` is humidity, `PP` precipitation, `VV` visibility, and `V` and `VM` wind speed summaries. The response is `PM_2_5`.

## Reading the results

The [project report](final.pdf) and saved notebook outputs document the original model comparisons. The regression notebooks read `data/combined_data/cleaned_data.csv`, a local table built from daily weather and hourly PM2.5 readings. The [public air quality dataset](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) provides related city observations with a different schema.

The XGBoost search uses the full table for parameter selection. Its reported error describes that experiment and includes rows seen during tuning. The [AQI classification study](https://github.com/AdwaiT-ctrl/aqi-project-portfolio#results-on-later-dates) evaluates a separate target using a chronological holdout.
