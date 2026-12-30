
# University Student Performance Prediction

An individual machine learning project that analyzes
university student academic data and predicts current
CGPA using Python and Random Forest Regression.

## Project Overview

This project explores academic performance patterns
among university students and develops a machine
learning model to estimate students' current CGPA.

It also provides an interactive dashboard for exploring
student data, academic performance, and study habits.

## Dataset

- Total student records: 1,194
- Usable records for model training: 1,193
- Number of original dataset columns: 31
- Target variable: Current CGPA

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Excel

## Machine Learning

The project uses Random Forest Regression to predict
current CGPA based on:

- Previous SGPA
- Daily study hours
- Class attendance
- Current semester
- Completed credits
- Daily skill development hours

## Model Evaluation

Random Forest achieved the following results
on the test dataset:

| Metric | Result |
|---|---:|
| MAE | 0.159 |
| RMSE | 0.245 |
| R2 Score | 0.855 |

Five-fold cross-validation:

| Metric | Average |
|---|---:|
| MAE | 0.164 |
| RMSE | 0.297 |
| R2 Score | 0.839 |

## Feature Analysis

Previous SGPA was the most important feature,
with an importance score of approximately 81.38%.

An experiment without previous SGPA reduced
the test R2 score from 0.855 to 0.207.

This suggests that previous academic performance
plays a major role in the model's predictions.

## Project Structure

Student-Performance-Analysis/
|
|-- app.py
|-- train_model.py
|-- compare_models.py
|-- cross_validation.py
|-- feature_experiment.py
|-- feature_analysis.py
|-- feature_importance.png
|-- models/
|   |-- cgpa_model.pkl
|-- data/
|   |-- Students_Performance_data_set.xlsx
|-- README.md

## Limitations

- Model performance depends heavily on previous SGPA.
- Predictions are estimates, not guaranteed CGPA results.
- Results depend on the quality and characteristics
  of the available dataset.
- Correlation and feature importance do not prove causation.

## Future Improvements

- Explore additional student-related features.
- Improve model generalization.
- Add more informative dashboard features.
- Improve prediction explanations.

## Author

UIT University
Knowledge Engineering Student

Individual Portfolio Project
