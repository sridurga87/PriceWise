# PriceWise — House Price Prediction App

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Status](https://img.shields.io/badge/Week%201-Implemented-success)

## Project Overview

PriceWise is an end-to-end machine learning project
developed as part of the SkillMe Machine Learning
Internship.

The project estimates median housing values using
economic, demographic and geographical characteristics.

Week 1 focuses on exploratory data analysis, baseline
modelling, Linear Regression and advanced evaluation.

## Problem Statement

Housing values depend on multiple factors, including
household income, housing characteristics, population
and geographical location.

PriceWise investigates these relationships and develops
a machine learning model for estimating median
housing values.

## Dataset Overview

The California Housing dataset is obtained from
Scikit-learn and is based on the 1990 California census.

| Property | Details |
|---|---|
| Total observations | 20,640 |
| Input features | 8 |
| Target variable | MedHouseVal |
| Training observations | 16,512 |
| Testing observations | 4,128 |
| Train-test split | 80:20 |
| Random state | 42 |
| Missing values | 0 |
| Duplicate records | 0 |
| Problem type | Supervised Regression |

Each observation represents a census block group,
not an individual property.

The target variable is measured in units of $100,000.

## Input Features

| Feature | Description |
|---|---|
| MedInc | Median household income |
| HouseAge | Median house age |
| AveRooms | Average rooms per household |
| AveBedrms | Average bedrooms per household |
| Population | Block group population |
| AveOccup | Average household occupancy |
| Latitude | Geographical latitude |
| Longitude | Geographical longitude |

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Visual Studio Code
- Git
- GitHub

## Machine Learning Workflow

1. Dataset loading and understanding
2. Data quality validation
3. Exploratory data analysis
4. Feature and target separation
5. Training and testing split
6. Average-price baseline model
7. Multiple Linear Regression
8. Model performance evaluation
9. Residual and error analysis
10. Five-fold cross-validation
11. Final quality validation

## Exploratory Data Analysis

### Housing Value Distribution

![Housing Distribution](assets/charts/01_house_price_distribution.png)

The distribution is positively skewed and contains
a concentration near the upper recorded value.

### Median Income vs Housing Value

![Income Relationship](assets/charts/02_income_vs_house_price.png)

Pearson correlation: **0.6881**

Higher-income areas generally exhibit higher median
housing values.

### House Age vs Housing Value

![House Age](assets/charts/03_house_age_vs_price.png)

Pearson correlation: **0.1056**

House age demonstrates a weak individual linear
relationship with housing value.

### Feature Correlation Analysis

![Correlation Heatmap](assets/charts/04_correlation_heatmap.png)

### Geographical Housing Value Analysis

![Geographical Analysis](assets/charts/07_geographical_housing_values.png)

Housing values demonstrate spatial variation across
California.

## Models Implemented

### Average-Price Baseline

DummyRegressor with the mean strategy is used to
establish a reference performance level.

It predicts the average target value calculated
exclusively from the training dataset.

### Multiple Linear Regression

Linear Regression learns relationships between
the eight input features and the target variable.

Ordinary Least Squares minimizes the sum of squared
residuals between actual and predicted values.

Both models are evaluated using the same test dataset.

## Model Performance

| Metric | Baseline | Linear Regression |
|---|---:|---:|
| MAE (USD) | $90,606.85 | $53,320.01 |
| RMSE (USD) | $114,485.64 | $74,558.14 |
| R2 Score | -0.0002 | 0.5758 |

### Understanding the Evaluation Metrics

- **MAE (Mean Absolute Error):** On average, the Linear Regression model's predicted median housing value differs from the actual recorded value by approximately $53,320.01, compared with $90,606.85 for the baseline.

- **RMSE (Root Mean Squared Error):** Unlike MAE, RMSE penalizes larger prediction errors more heavily by squaring errors before averaging and taking the square root.

- **R² (Coefficient of Determination):** The model explains approximately 57.58% of the variation in median housing values in the held-out test dataset.

### Data Preprocessing

The dataset was checked for missing values, duplicate
records, infinite values and potential outliers.

No missing-value imputation, duplicate removal,
feature scaling or outlier removal was applied.

All 20,640 original observations were retained.

The dataset was divided into an 80:20 training and
testing split using random_state=42.

Model training was performed exclusively on the
training dataset, and final performance was measured
on the held-out test dataset.

### Performance Improvement

- MAE reduction: **41.15%**
- RMSE reduction: **34.88%**
- Average absolute error reduction: **$37,286.84**
- Individual predictions improved: **72.75%**

![Model Comparison](assets/charts/08_model_performance_comparison.png)

Linear Regression successfully outperformed the
average-price baseline on the held-out test dataset.

## Actual vs Predicted Housing Values

![Actual vs Predicted](assets/charts/09_actual_vs_predicted.png)

The diagonal reference line represents perfect
predictions. Deviations from this line represent
prediction errors.

## Advanced Model Evaluation

### Residual Analysis

![Residual Analysis](assets/charts/10_residual_scatter_plot.png)

Residual analysis investigates the direction and
magnitude of prediction errors.

### Error Distribution

![Error Distribution](assets/charts/11_residual_distribution.png)

### Price Segment Analysis

![Price Segment Analysis](assets/charts/14_price_segment_performance.png)

Highest-error segment by dollar MAE:
**$400K and above**

### Five-Fold Cross-Validation

Cross-validation is performed exclusively on
the training dataset.

| Metric | Result |
|---|---:|
| Number of folds | 5 |
| Average CV MAE | $52,906.07 |
| CV standard deviation | $938.31 |
| Final test MAE | $53,320.01 |

![Cross Validation](assets/charts/15_cross_validation_performance.png)

## Key Findings

1. Median income has a strong positive individual
   linear association with median housing value.

2. House age has a comparatively weak individual
   linear relationship with housing value.

3. Geographical location contributes useful information
   about housing value patterns.

4. Linear Regression reduces mean absolute error
   by 41.15% compared with the baseline.

5. Extreme feature values and the upper target-value
   cap may influence model performance.

## Quality Assurance

| Quality indicator | Result |
|---|---:|
| Automated checks passed | 16/16 |
| Saved visualizations | 15 |
| Exported CSV files | 8 |

## Project Structure

```text
PriceWise/
    assets/
        charts/
    notebooks/
        Week_1_EDA_Regression.ipynb
    results/
    .gitignore
    README.md
    requirements.txt
    requirements-lock.txt
```

## Installation and Execution

1. Download or clone this repository.

2. Open the project folder in Visual Studio Code.

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

5. Install the required packages:

```bash
python -m pip install -r requirements.txt
```

6. Open the Jupyter notebook:

`notebooks/Week_1_EDA_Regression.ipynb`

7. Select the Python virtual environment and run
   all cells sequentially.

The dataset is downloaded automatically through
Scikit-learn during the first execution.

## Model Limitations

- The dataset represents historical 1990 census data.
- Predictions represent area-level median housing
  values rather than individual property prices.
- The target variable is capped near $500,000.
- Linear Regression may not capture complex nonlinear
  relationships.
- Negative predictions are mathematically possible.
- The model is not validated for current housing markets.

## Internship Roadmap

| Week | Task | Status |
|---|---|---|
| Week 1 | EDA and Linear Regression | Implemented |
| Week 2 | Decision Trees and Random Forest | Upcoming |
| Week 3 | Streamlit Prediction Application | Upcoming |
| Week 4 | What-if Analysis and Final Application | Upcoming |

## References

- [California Housing Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)

## Acknowledgement

Developed as part of the SkillMe Machine Learning
Internship for educational and portfolio purposes.

---

**PriceWise | Machine Learning | Predictive Analytics**
