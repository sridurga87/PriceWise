# PriceWise — House Price Prediction App

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Status](https://img.shields.io/badge/Weeks%201--2-Implemented-success)

## Project Overview

PriceWise is an end-to-end machine learning project
developed as part of the SkillMe Machine Learning
Internship.

The project estimates median housing values using
economic, demographic and geographical characteristics.

Week 1 focuses on exploratory data analysis, baseline
modelling, Linear Regression and advanced evaluation.

Week 2 adds nonlinear models, feature engineering, optimization and model serialization.

Week 3 integrates the optimized model into an interactive Streamlit application with real-time predictions, input validation, historical price visualization, two-house comparison and comprehensive application testing.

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
- Streamlit
- Plotly
- Joblib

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

```
PriceWise/
    assets/
        charts/
            week2/
            week3/
        screenshots/
            week3/
    notebooks/
        Week_1_EDA_Regression.ipynb
        Week_2_Model_Optimization.ipynb
        Week_2_Model_Validation.ipynb
        Week_3_App_Validation.ipynb
    models/
        price_model.joblib
        model_metadata.json
        feature_ranges.json
        model_checksum.sha256
        reference_predictions.csv
        housing_price_distribution.csv
    results/
    src/
        prediction_engine.py
    app.py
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
| Week 2 | Model Optimization and Serialization | Implemented |
| Week 3 | Streamlit Prediction Application | Implemented |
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

<!-- WEEK2_START -->

---

# Week 2 — Better Models and Avoiding Overfitting

## Week 2 Overview

PriceWise compares nonlinear regression models, evaluates overfitting and feature engineering, and prepares a reusable model for the Streamlit application.

The dataset contains 20,640 observations, with 16,512 training and 4,128 testing observations. Model selection uses five-fold training cross-validation with MAE.

## Decision Tree and Overfitting

An unrestricted tree can fit training data closely but generalize poorly. The training and testing errors below demonstrate the effect of model complexity.

| Model | MAE (USD) | RMSE (USD) | R2 |
| --- | --- | --- | --- |
| Unrestricted Tree - Training | 0 | 0 | 1 |
| Unrestricted Tree - Testing | 45,417.1194 | 70,303.3227 | 0.6228 |

### Tree depth experiment

| Max Depth | Training MAE (USD) | Testing MAE (USD) | Generalization Gap (USD) |
| --- | --- | --- | --- |
| 3 | 58,872.392 | 59,782.8073 | 910.4153 |
| 5 | 50,634.7112 | 52,225.9297 | 1,591.2185 |
| 10 | 31,919.5749 | 43,348.7912 | 11,429.2163 |
| 20 | 2,304.7037 | 45,038.5311 | 42,733.8274 |

## Random Forest and Cross-validation

Random Forest averages predictions from 100 randomized trees with maximum depth 12. Candidate models were compared using identical training folds.

| Model | Mean CV MAE (USD) | CV MAE Std (USD) |
| --- | --- | --- |
| Random Forest | 34,848.0542 | 601.033 |
| Decision Tree | 43,343.0831 | 1,078.2188 |
| Linear Regression | 52,906.0736 | 938.3104 |

## Feature Engineering

Bedroom-to-Room Ratio = AveBedrms / AveRooms. The original and engineered configurations were evaluated rather than assuming that an extra feature improves performance.

| Configuration | Number of Features | Mean CV MAE (USD) | CV MAE Std (USD) |
| --- | --- | --- | --- |
| Original Features | 8 | 34,848.0542 | 601.033 |
| Engineered Features | 9 | 35,031.5264 | 634.8889 |

Final feature configuration: **Engineered Features**.

## Random Forest Feature Importance

| Feature | Importance (%) |
| --- | --- |
| MedInc | 55.9902 |
| AveOccup | 13.6665 |
| Latitude | 8.1046 |
| Longitude | 8.0875 |
| HouseAge | 4.9674 |
| AveRooms | 2.5827 |
| BedroomRoomRatio | 2.573 |
| Population | 2.105 |
| AveBedrms | 1.923 |

Importance measures predictive contribution, not causation. The importance values describe the Random Forest experiment, not necessarily the final selected estimator.

## Gradient Boosting and Hyperparameter Optimization

Histogram Gradient Boosting was evaluated as a stretch goal. RandomizedSearchCV evaluated 12 configurations using five-fold cross-validation.

## Final Model Leaderboard

| Rank | Configuration | Number of Features | Mean CV MAE (USD) | CV MAE Std (USD) |
| --- | --- | --- | --- | --- |
| 1 | Gradient Boosting - Optimized | 9 | 30,126.0128 | 553.662 |
| 2 | Gradient Boosting - Engineered | 9 | 30,682.3105 | 856.2278 |
| 3 | Gradient Boosting - Original | 8 | 30,710.9392 | 924.4605 |
| 4 | Random Forest - Original | 8 | 34,848.0542 | 601.033 |
| 5 | Random Forest - Engineered | 9 | 35,031.5264 | 634.8889 |
| 6 | Decision Tree - Original | 8 | 43,343.0831 | 1,078.2188 |
| 7 | Linear Regression - Original | 8 | 52,906.0736 | 938.3104 |

## Final Model Performance

- Selected model: **Gradient Boosting - Optimized**
- CV MAE: **$30,126.01**
- Test MAE: **$28,852.94**
- Test RMSE: **$44,201.16**
- Test R²: **0.8509**
- MAE reduction relative to Week 1: **45.89%**

## Week 1 vs Week 2

| Model | MAE (USD) | RMSE (USD) | R2 |
| --- | --- | --- | --- |
| Week 1 - Average Baseline | 90,606.8549 | 114,485.6354 | -0.0002 |
| Week 1 - Linear Regression | 53,320.013 | 74,558.1383 | 0.5758 |
| Week 2 - Gradient Boosting | 28,852.9366 | 44,201.1578 | 0.8509 |

## Model Serialization and Validation

The saved estimator is `HistGradientBoostingRegressor` with 9 required model features. The saved serialization comparison is shown below.

| Model | MAE (USD) | RMSE (USD) | R2 |
| --- | --- | --- | --- |
| Original Trained Model | 28,852.9366 | 44,201.1578 | 0.8509 |
| Reloaded Model | 28,852.9366 | 44,201.1578 | 0.8509 |

### Input validation results

| Test | Status | Message |
| --- | --- | --- |
| Zero average rooms | PASS | Average rooms must be greater than zero. |
| Negative bedrooms | PASS | Average bedrooms cannot be negative. |
| Bedrooms greater than rooms | PASS | Average bedrooms cannot exceed average rooms. |
| Missing income | PASS | Missing required features: ['MedInc'] |
| Infinite income | PASS | All input values must be finite. |
| Missing numerical value | PASS | All input values must be finite. |

### Deployment artifacts

- [price_model.joblib](models/price_model.joblib)
- [model_metadata.json](models/model_metadata.json)
- [feature_ranges.json](models/feature_ranges.json)
- [model_checksum.sha256](models/model_checksum.sha256)
- [reference_predictions.csv](models/reference_predictions.csv)

The [independent validation notebook](notebooks/Week_2_Model_Validation.ipynb) can check reference predictions without retraining. Only load trusted Joblib files.

## Visual Results

### Unrestricted Tree Overfitting

![Unrestricted Tree Overfitting](assets/charts/week2/01_unrestricted_tree_overfitting.png)

### Tree Depth Vs Mae

![Tree Depth Vs Mae](assets/charts/week2/02_tree_depth_vs_mae.png)

### Model Cross Validation Comparison

![Model Cross Validation Comparison](assets/charts/week2/06_model_cross_validation_comparison.png)

### Feature Engineering Comparison

![Feature Engineering Comparison](assets/charts/week2/14_feature_engineering_comparison.png)

### Random Forest Feature Importance

![Random Forest Feature Importance](assets/charts/week2/16_random_forest_feature_importance.png)

### Permutation Feature Importance

![Permutation Feature Importance](assets/charts/week2/18_permutation_feature_importance.png)

### Hyperparameter Optimization Results

![Hyperparameter Optimization Results](assets/charts/week2/20_hyperparameter_optimization_results.png)

### Final Model Leaderboard

![Final Model Leaderboard](assets/charts/week2/22_final_model_leaderboard.png)

### Week1 Vs Week2 Performance

![Week1 Vs Week2 Performance](assets/charts/week2/23_week1_vs_week2_performance.png)

### Final Actual Vs Predicted

![Final Actual Vs Predicted](assets/charts/week2/25_final_actual_vs_predicted.png)

### Final Residual Distribution

![Final Residual Distribution](assets/charts/week2/26_final_residual_distribution.png)

### Housing Scenario Predictions

![Housing Scenario Predictions](assets/charts/week2/28_housing_scenario_predictions.png)

## Reproduce Week 2

Install dependencies with `python -m pip install -r requirements.txt`. Run the [optimization notebook](notebooks/Week_2_Model_Optimization.ipynb) to reproduce the experiments, or run the independent validation notebook to check the saved model.

## Limitations

- Historical 1990 census block-group values, not current individual property prices.
- Target values are capped near $500,000.
- Random splitting does not establish geographic generalization.
- The test set was previously used for Week 1 and required tree-depth demonstrations; it is not a pristine external holdout.
- Tuning CV scores may be optimistic.
- Predictions outside training ranges may be unreliable.

## Next Steps

Week 3 will integrate the saved model into an interactive Streamlit application.

<!-- WEEK2_END -->

<!-- WEEK3_START -->

---

## Week 3 - Interactive Streamlit Application

**Milestone:** Model deployment, interactive inference,
application validation and robust error handling.

Week 3 transforms the optimized machine learning model
developed in Week 2 into an interactive Streamlit
application called PriceWise.

Users can configure housing characteristics and
immediately obtain estimated historical median
housing values.

The trained model is reused without additional training.

### Week 3 Deliverables

- Interactive Streamlit application with eight inputs.
- Automatic Bedroom-to-Room Ratio feature engineering.
- Exact model feature ordering.
- Cached model loading.
- Training-derived input limits.
- Historical housing distribution visualization.
- Invalid input validation.
- Missing model error handling.
- Two-house comparison mode.
- Reference prediction verification.
- Reset controls.
- Downloadable CSV prediction reports.
- Automated Streamlit application tests.

### Application Architecture

```mermaid
flowchart TD
    A[User Input Widgets] --> B[Input Validation]
    B --> C{Valid Inputs?}
    C -->|No| D[Warning and Prediction Paused]
    C -->|Yes| E[Feature Engineering]
    E --> F[Ordered DataFrame]
    F --> G[Saved Gradient Boosting Model]
    G --> H[Prediction in Target Units]
    H --> I[Convert to USD]
    I --> J[Prediction Dashboard]
    I --> K[Historical Distribution]
    I --> L[Downloadable Report]
```

### Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Application and inference logic |
| Streamlit | Interactive web application |
| Scikit-learn | Trained machine learning model |
| Pandas | DataFrame construction and reports |
| NumPy | Numerical operations and validation |
| Plotly | Interactive visualizations |
| Matplotlib | Notebook testing visualizations |
| Joblib | Model serialization |
| Streamlit AppTest | Automated UI testing |

### How to Run PriceWise

Clone the repository:

```bash
git clone https://github.com/sridurga87/PriceWise.git
cd PriceWise
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Activate on macOS or Linux:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

For exact package-version reproduction, use
requirements-lock.txt in a compatible Python environment.

Launch the application:

```bash
streamlit run app.py
```

Open http://localhost:8501 in a browser.

The trained model and supporting artifacts are
included in the repository. No model retraining
is required.

### Model Performance

| Metric | Value |
| --- | --- |
| Selected model | Gradient Boosting - Optimized |
| Test MAE | $28,852.94 |
| Test RMSE | $44,201.16 |
| Test R-squared | 0.8509 |
| Cross-validation MAE | $30,126.01 |
| Week 1 MAE | $53,320.01 |
| MAE reduction vs Week 1 | 45.89% |

These metrics are inherited from the Week 2
trained model evaluation.

Week 3 evaluates application functionality and
prediction consistency rather than retraining
or improving the model.

### Input Processing and Feature Engineering

The application accepts eight original features:

1. Median household income.
2. Median house age.
3. Average rooms per household.
4. Average bedrooms per household.
5. Census block group population.
6. Average household occupancy.
7. Latitude.
8. Longitude.

The ninth feature is calculated automatically:

```python
BedroomRoomRatio = AveBedrms / AveRooms
```

The prepared DataFrame follows the exact feature
names and ordering expected by the trained model.

The model output is converted to US dollars:

```python
estimated_value_usd = raw_prediction * 100000
```

### Comprehensive Application Testing

| Test Category | Total | Passed | Failed | Pass Rate |
| --- | --- | --- | --- | --- |
| Normal and extreme scenarios | 10 | 10 | 0 | 100.0% |
| Invalid input tests | 13 | 13 | 0 | 100.0% |
| Reference prediction tests | 10 | 10 | 0 | 100.0% |
| Missing artifact tests | 3 | 3 | 0 | 100.0% |
| Automated Streamlit UI tests | 8 | 8 | 0 | 100.0% |
| Manual missing model checks | 5 | 5 | 0 | 100.0% |
| **Total** | 49 | 49 | 0 | 100.0% |

The testing process covers valid and extreme inputs,
invalid combinations, missing artifacts, reference
predictions, automated interface behaviour and
manual recovery checks.

![Comprehensive Testing Summary](assets/charts/week3/06_comprehensive_testing_summary.png)

Passing these checks demonstrates application
functionality and reproducibility. It does not
establish perfect prediction accuracy.

### Normal and Extreme Input Testing

| Scenario | Estimated Value | Warnings | Status |
| --- | --- | --- | --- |
| Default configuration | $214,623.65 | 0 | PASS |
| Lower-income neighbourhood | $163,243.35 | 0 | PASS |
| Middle-income neighbourhood | $261,930.28 | 0 | PASS |
| Higher-income neighbourhood | $497,602.24 | 0 | PASS |
| Older housing | $209,844.63 | 0 | PASS |
| Newer housing | $235,139.01 | 1 | PASS |
| Minimum training income | $183,920.24 | 1 | PASS |
| Maximum training income | $436,413.29 | 1 | PASS |
| Minimum training house age | $235,139.01 | 1 | PASS |
| Maximum training house age | $223,797.58 | 0 | PASS |

The scenarios include typical housing configurations
and boundary values derived from the training dataset.

### Extreme Input Observations

| Scenario | Estimated Value | Observation |
| --- | --- | --- |
| Default configuration | $214,623.65 | No automatic concern identified. |
| Lower-income neighbourhood | $163,243.35 | No automatic concern identified. |
| Middle-income neighbourhood | $261,930.28 | No automatic concern identified. |
| Higher-income neighbourhood | $497,602.24 | No automatic concern identified. |
| Older housing | $209,844.63 | No automatic concern identified. |
| Newer housing | $235,139.01 | Input combination triggered warnings. |
| Minimum training income | $183,920.24 | Input combination triggered warnings. Boundary input; interpret cautiously. |
| Maximum training income | $436,413.29 | Input combination triggered warnings. Boundary input; interpret cautiously. |
| Minimum training house age | $235,139.01 | Input combination triggered warnings. Boundary input; interpret cautiously. |
| Maximum training house age | $223,797.58 | Boundary input; interpret cautiously. |

A numerical prediction does not guarantee that an
unusual housing configuration is realistic.

The training limits constrain individual features
but do not establish that every possible combination
of those features occurred in the training data.

### Reference Prediction Verification

- Reference observations tested: 10
- Matching predictions: 10
- Maximum absolute difference: $0.0000000000

The prediction engine reproduces the saved Week 2
reference predictions within the defined numerical
tolerance.

The application also includes a reference observation
loader for interactive notebook-to-app verification.

### Stretch Goal - Compare Two Houses

The optional comparison mode allows users to configure
two independent housing scenarios and compare their
estimated historical median housing values.

| Configuration | Estimated Value | Bedroom-to-Room Ratio |
| --- | --- | --- |
| House A | $234,768.43 | 0.2000 |
| House B | $474,125.60 | 0.2143 |

- Absolute difference: $239,357.18
- House B relative to House A: +101.95%

The comparison demonstrates model behaviour for
synthetic configurations rather than actual
individual properties.

### Error Handling and Recovery

The application rejects impossible inputs such as
average bedrooms exceeding average rooms.

Invalid configurations produce warnings and
predictions are suppressed until the inputs
are corrected.

Missing model files produce a clear error message
and recovery instructions instead of an
unhandled application exception.

The missing-model browser test temporarily renamed
the trained model file and restored it afterwards.

SHA-256 checksum verification confirmed that the
original Week 2 model artifact remained unchanged.

### Application Screenshots

#### Main Application Dashboard

![Main Application Dashboard](assets/screenshots/week3/01_main_dashboard.png)

#### Historical Housing Distribution

![Historical Housing Distribution](assets/screenshots/week3/02_historical_distribution.png)

#### Model Performance Dashboard

![Model Performance Dashboard](assets/screenshots/week3/03_model_performance.png)

#### Two-House Comparison

![Two-House Comparison](assets/screenshots/week3/04_two_house_comparison.png)

#### Reference Prediction Verification

![Reference Prediction Verification](assets/screenshots/week3/05_reference_verification.png)

#### Invalid Input Handling

![Invalid Input Handling](assets/screenshots/week3/06_invalid_input_warning.png)

#### Missing Model Error Handling

![Missing Model Error Handling](assets/screenshots/week3/07_missing_model_handling.png)

### Week 3 Project Artifacts

| Artifact | Location |
| --- | --- |
| Streamlit application | [app.py](app.py) |
| Prediction engine | [prediction_engine.py](src/prediction_engine.py) |
| Validation notebook | [Week 3 Notebook](notebooks/Week_3_App_Validation.ipynb) |
| Trained model | [Model](models/price_model.joblib) |
| Model metadata | [Metadata](models/model_metadata.json) |
| Training feature ranges | [Feature Ranges](models/feature_ranges.json) |
| Reference predictions | [Reference Data](models/reference_predictions.csv) |
| Historical distribution | [Housing Data](models/housing_price_distribution.csv) |
| Dependencies | [Requirements](requirements.txt) |
| Exact package versions | [Dependency Lock](requirements-lock.txt) |
| Testing summary | [Testing Results](results/week3_comprehensive_testing_summary.csv) |
| Scenario observations | [Observations](results/week3_scenario_observations.csv) |
| Automated UI tests | [UI Tests](results/week3_automated_ui_tests.csv) |
| Final readiness | [Validation Results](results/week3_final_readiness.csv) |

### Week 3 Deliverable Summary

- Application modes: 2
- Original input features: 8
- Model input features: 9
- Comprehensive test checks: 49
- Passed checks: 49
- Failed checks: 0
- Week 3 visualizations: 6
- Week 3 result CSV files: 20
- Application screenshots: 7
- Original model checksum preserved: Yes

### Challenges and Learning Outcomes

During application development, several interface
and compatibility issues were identified and addressed.

- HTML header rendering was corrected using st.html.
- Deprecated Streamlit width parameters were updated.
- Mixed-type model information tables were standardized.
- Overlapping chart annotations were replaced with legends.
- Notebook configuration recovery was added to handle
  kernel restarts.
- Input validation was separated from prediction logic.
- Cached model loading was combined with file existence
  checks to support graceful missing-file handling.

These improvements demonstrate the importance of
software reliability alongside machine learning
model performance.

### Limitations

- The dataset represents the 1990 California census.
- Predictions describe census block group median
  housing values, not individual property prices.
- The application does not estimate current
  real estate market prices.
- Historical target values are capped near $500,001.
- Extreme and unusual feature combinations may
  produce unreliable predictions.
- MAE is an aggregate evaluation metric and
  not an individual prediction interval.
- R-squared is not a prediction accuracy percentage.
- Random train-test splitting does not establish
  geographical generalization.
- Application testing does not replace external
  predictive validation.

### Next Milestone - Week 4

The next stage will focus on model interpretation,
what-if analysis, geographical visualization
and final project presentation.

<!-- WEEK3_END -->
