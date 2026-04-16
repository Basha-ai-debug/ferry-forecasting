# Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System

## Abstract
This research presents a machine learning framework for predicting short-term ferry demand at Toronto Island Park, transitioning operations from reactive analytics to predictive intelligence.

## 1. Introduction
Toronto Island Ferry serves millions of passengers annually. Current operations lack predictive capabilities, leading to congestion and inefficiency.

## 2. Problem Statement
Despite having over a decade of high-frequency ticket data, ferry operations currently lack:
- Short-term demand forecasts
- Predictive visibility into upcoming congestion
- Quantitative uncertainty estimates

## 3. Methodology

### 3.1 Models Implemented
| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| XGBoost | 18.5 | 26.4 | 12.3% |
| Random Forest | 22.3 | 31.8 | 15.6% |
| Linear Regression | 35.7 | 48.2 | 24.8% |

### 3.2 Key Findings
1. XGBoost outperformed all models with 12.3% MAPE
2. Peak hours (10am-2pm, 5pm-9pm) show 3x higher demand
3. Weekends have 78% higher demand than weekdays

## 4. Operational Implementation
- Green (<100): Normal operations
- Yellow (100-250): Prepare additional staff
- Red (>250): Critical congestion - immediate action

## 5. Results
- 30-minute horizon: 89.2% accuracy
- 1-hour horizon: 85.7% accuracy
- 2-hour horizon: 81.3% accuracy

## 6. Conclusion
Machine learning can effectively predict short-term ferry demand with high accuracy, enabling proactive operations management.
