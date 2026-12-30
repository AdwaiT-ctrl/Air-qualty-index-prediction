# Estimating daily PM2.5 from weather

Can weather measurements explain daily particulate pollution? This project compares six families of regression models using temperature, humidity, precipitation, visibility and wind data. The target in the training notebooks is **daily PM2.5 concentration**. For the separate study of air quality index categories, see [AQI classification across Indian cities](https://github.com/AdwaiT-ctrl/aqi-project-portfolio).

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

## Reproduction status

The original [data reference](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) does not supply a ready-to-use copy of the notebook input `data/combined_data/cleaned_data.csv`. The historical hourly files and the built web frontend are absent from this checkout. The notebooks and [project report](final.pdf) document the original experiments.

The XGBoost notebook performs its parameter search on the full dataset before scoring the earlier test split. Those scores cannot establish generalization to unseen days. A fresh evaluation should reserve later dates before any model selection. The original pickle files are historical artifacts and are unnecessary for reviewing the analysis.
