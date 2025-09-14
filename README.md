# Room Occupancy Estimation - Machine Learning Analysis

A comprehensive machine learning project that predicts room occupancy count using sensor data from the UCI Machine Learning Repository.

## 📊 Project Overview

This project analyzes room occupancy patterns using various environmental sensors and implements multiple machine learning models to predict the number of people in a room. The dataset contains 10,129 observations with 19 features including temperature, light, sound, CO2, and PIR (Passive Infrared) sensor readings.

## 🎯 Objective

Predict the `Room_Occupancy_Count` (0-3 people) using environmental sensor data and compare the performance of different machine learning algorithms.

## 📁 Project Structure

```
RoomOccupancy/
├── data/
│   └── Occupancy_Estimation.csv    # Dataset (downloaded automatically)
├── venv/                           # Python virtual environment
├── download_data.py                # Script to download dataset from UCI ML Repository
├── explore_data.py                 # Data exploration and analysis
├── ml_analysis.py                  # Complete ML pipeline with multiple models
├── model_comparison.png            # Model performance visualization
├── feature_importance.png          # Feature importance analysis
├── requirements.txt                # Python dependencies
├── .gitignore                     # Git ignore file for Python projects
└── README.md                      # This file
```

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset
```bash
python3 download_data.py
```

### 3. Run Analysis
```bash
python3 ml_analysis.py
```

## 📊 Dataset Features

The dataset includes 19 features from various sensors:

### Environmental Sensors
- **Temperature**: S1_Temp, S2_Temp, S3_Temp, S4_Temp
- **Light**: S1_Light, S2_Light, S3_Light, S4_Light
- **Sound**: S1_Sound, S2_Sound, S3_Sound, S4_Sound
- **CO2**: S5_CO2, S5_CO2_Slope
- **Motion**: S6_PIR, S7_PIR (Passive Infrared sensors)

### Temporal Features
- **Date/Time**: Date, Time (converted to Hour, DayOfWeek, Month)

### Target Variable
- **Room_Occupancy_Count**: Number of people in room (0, 1, 2, or 3)

## 🤖 Machine Learning Models Implemented

The project implements and compares 10 different machine learning models:

1. **Linear Regression**
2. **Ridge Regression**
3. **Lasso Regression**
4. **Decision Tree**
5. **Random Forest**
6. **Gradient Boosting**
7. **XGBoost**
8. **Support Vector Machine (RBF kernel)**
9. **Support Vector Machine (Linear kernel)**
10. **K-Nearest Neighbors**

## 📈 Results and Performance

### 🏆 Top Performing Models

| Rank | Model | R² Score | RMSE | MAE | CV R² Score |
|------|-------|----------|------|-----|-------------|
| 🥇 | **Random Forest** | **0.9915** | **0.0821** | **0.0067** | **0.9916** |
| 🥈 | Gradient Boosting | 0.9872 | 0.1011 | 0.0233 | 0.9869 |
| 🥉 | K-Nearest Neighbors | 0.9870 | 0.1017 | 0.0103 | 0.9850 |
| 4th | XGBoost | 0.9863 | 0.1046 | 0.0076 | 0.9896 |
| 5th | SVM (RBF) | 0.9844 | 0.1117 | 0.0528 | 0.9826 |

### Key Insights

- **Random Forest achieved exceptional performance** with 99.15% variance explained
- **Tree-based models significantly outperformed linear models** for this task
- **Ensemble methods** (Random Forest, Gradient Boosting) showed superior performance
- **Cross-validation scores** confirm model stability and generalization capability

## 📊 Visualizations

### Model Performance Comparison
![Model Comparison](model_comparison.png)

This comprehensive visualization shows:
- **Top Left**: R² Score comparison across all models
- **Top Right**: RMSE comparison (lower is better)
- **Bottom Left**: Cross-validation R² scores for model stability assessment
- **Bottom Right**: Actual vs Predicted scatter plot for the best model (Random Forest)

### Feature Importance Analysis
![Feature Importance](feature_importance.png)

This visualization displays feature importance for tree-based models:
- **Random Forest**: Shows which sensors contribute most to predictions
- **Gradient Boosting**: Feature ranking for gradient boosting model
- **XGBoost**: XGBoost feature importance scores
- **Decision Tree**: Single tree feature importance

## 🔍 Key Findings

1. **Sensor Effectiveness**: Light and PIR sensors showed high importance for occupancy detection
2. **Temporal Patterns**: Time-based features (Hour, Day of Week) contributed significantly to model performance
3. **Model Selection**: Ensemble methods proved most effective for this multi-class regression problem
4. **Accuracy**: The best model achieves near-perfect accuracy with RMSE of 0.0821

## 🛠 Technical Implementation

### Data Preprocessing
- Datetime feature engineering (Hour, DayOfWeek, Month)
- Feature scaling for distance-based algorithms (SVM, KNN)
- Train-test split with stratification
- Cross-validation for robust performance estimation

### Model Evaluation Metrics
- **R² Score**: Coefficient of determination
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **Cross-Validation**: 5-fold cross-validation for generalization assessment

## 📋 Requirements

```
urllib3>=1.26.0
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.1.0
matplotlib>=3.5.0
seaborn>=0.11.0
xgboost>=1.6.0
```

## 🎯 Future Enhancements

- **Real-time prediction**: Implement streaming data processing
- **Feature engineering**: Explore interaction features and polynomial terms
- **Deep learning**: Experiment with neural networks for comparison
- **Hyperparameter optimization**: Grid search for optimal parameters
- **Model deployment**: Create REST API for occupancy predictions

## 📄 Data Source

Dataset: [Room Occupancy Estimation Dataset](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation)
Repository: UCI Machine Learning Repository
License: Open Source

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements or additional features.

## 📞 Contact

For questions or suggestions about this analysis, please open an issue in the repository.

---

*This project demonstrates the application of multiple machine learning techniques to real-world sensor data for occupancy estimation, achieving exceptional predictive performance with practical implications for smart building systems.*