# 04 — Mini Projects

Suggested mini-projects distilled from the course case studies. Each project
maps onto the full data-mining lifecycle taught in the course: problem
framing → data preparation → modelling → evaluation → ethical and
sustainability review.

## 1. Comparative classification for sustainable urban mobility
Predict hourly bike-rental demand (High/Low) from calendar and weather
attributes; compare Decision Tree vs k-NN vs ANN with a shared test set.
- Dataset: UCI Bike Sharing (`hour.csv`) — see `../03_Datasets`.
- Deliverables: EDA, preprocessing with leakage control, three models,
  confusion-matrix comparison, one operational implication + one limitation.

## 2. Association rules for eco-conscious retail
Mine frequent calendar/weather conditions from the same records with
Apriori; interpret support, confidence and lift for fleet planning.
- Constraint: exclude outcome variables (rental counts) from the items.

## 3. Smart energy anomaly watch
Using the appliance-energy dataset: profile consumption with clustering,
flag unusual days with IQR and Isolation Forest, and estimate the carbon
footprint of the analysis itself (green-computing review).

## 4. Responsible student-performance screener
Design (not necessarily build) an early-warning model with an explicit
privacy, bias, fairness, GDPR and sustainability assessment — following the
responsible-data-mining framework of Session 11.

## Report expectations
Typeset PDF report + executable notebook; document data, preprocessing,
parameters, thresholds, evaluation, and limitations. Random seed
(`random_state=42`) for reproducibility.
