#!/usr/bin/env python3
"""
Machine Learning Analysis for Room Occupancy Count Prediction
Implements multiple models and compares their performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

class RoomOccupancyPredictor:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.best_model = None

    def load_and_preprocess_data(self, filepath='data/Occupancy_Estimation.csv'):
        """Load and preprocess the dataset"""
        print("Loading and preprocessing data...")

        # Load dataset
        df = pd.read_csv(filepath)

        # Create datetime features
        df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
        df['Hour'] = df['DateTime'].dt.hour
        df['DayOfWeek'] = df['DateTime'].dt.dayofweek
        df['Month'] = df['DateTime'].dt.month

        # Select features (excluding Date, Time, DateTime)
        feature_cols = [col for col in df.columns if col not in ['Date', 'Time', 'DateTime', 'Room_Occupancy_Count']]

        X = df[feature_cols]
        y = df['Room_Occupancy_Count']

        print(f"Features selected: {feature_cols}")
        print(f"Dataset shape: {X.shape}")
        print(f"Target distribution:")
        print(y.value_counts().sort_index())

        return X, y

    def initialize_models(self):
        """Initialize all machine learning models"""
        print("\nInitializing models...")

        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=15),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, max_depth=6),
            'SVM (RBF)': SVR(kernel='rbf', C=1.0, gamma='scale'),
            'SVM (Linear)': SVR(kernel='linear', C=1.0),
            'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=5)
        }

        print(f"Initialized {len(self.models)} models")

    def train_and_evaluate_models(self, X, y, test_size=0.2):
        """Train and evaluate all models"""
        print(f"\nSplitting data: {int((1-test_size)*100)}% train, {int(test_size*100)}% test")

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")

        # Train and evaluate each model
        print("\nTraining and evaluating models...")

        for name, model in self.models.items():
            print(f"\nTraining {name}...")

            try:
                # Use scaled data for SVM and KNN, original for tree-based models
                if name in ['SVM (RBF)', 'SVM (Linear)', 'K-Nearest Neighbors', 'Linear Regression', 'Ridge Regression', 'Lasso Regression']:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)

                    # Cross-validation with scaled data
                    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)

                    # Cross-validation with original data
                    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')

                # Calculate metrics
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                rmse = np.sqrt(mse)

                # Store results
                self.results[name] = {
                    'MSE': mse,
                    'MAE': mae,
                    'RMSE': rmse,
                    'R2': r2,
                    'CV_R2_mean': cv_scores.mean(),
                    'CV_R2_std': cv_scores.std(),
                    'predictions': y_pred,
                    'actual': y_test
                }

                print(f"  R² Score: {r2:.4f}")
                print(f"  RMSE: {rmse:.4f}")
                print(f"  MAE: {mae:.4f}")
                print(f"  CV R² Score: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

            except Exception as e:
                print(f"  Error training {name}: {str(e)}")
                continue

    def compare_models(self):
        """Compare model performance and identify the best model"""
        print("\n" + "="*50)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*50)

        # Create comparison DataFrame
        comparison_data = []
        for name, metrics in self.results.items():
            comparison_data.append({
                'Model': name,
                'R² Score': metrics['R2'],
                'RMSE': metrics['RMSE'],
                'MAE': metrics['MAE'],
                'CV R² Mean': metrics['CV_R2_mean'],
                'CV R² Std': metrics['CV_R2_std']
            })

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('R² Score', ascending=False)

        print(comparison_df.to_string(index=False, float_format='%.4f'))

        # Identify best model
        self.best_model = comparison_df.iloc[0]['Model']
        print(f"\nBest Model: {self.best_model}")
        print(f"Best R² Score: {comparison_df.iloc[0]['R² Score']:.4f}")

        return comparison_df

    def create_visualizations(self):
        """Create visualizations for model comparison"""
        print("\nCreating visualizations...")

        # Set up the plotting style
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Room Occupancy Count Prediction - Model Comparison', fontsize=16, fontweight='bold')

        # Prepare data for plotting
        models = list(self.results.keys())
        r2_scores = [self.results[model]['R2'] for model in models]
        rmse_scores = [self.results[model]['RMSE'] for model in models]
        mae_scores = [self.results[model]['MAE'] for model in models]
        cv_r2_means = [self.results[model]['CV_R2_mean'] for model in models]

        # Plot 1: R² Scores
        axes[0, 0].barh(models, r2_scores, color='skyblue', edgecolor='navy')
        axes[0, 0].set_xlabel('R² Score')
        axes[0, 0].set_title('R² Score Comparison')
        axes[0, 0].grid(axis='x', alpha=0.3)

        # Add value labels
        for i, v in enumerate(r2_scores):
            axes[0, 0].text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)

        # Plot 2: RMSE
        axes[0, 1].barh(models, rmse_scores, color='lightcoral', edgecolor='darkred')
        axes[0, 1].set_xlabel('RMSE')
        axes[0, 1].set_title('RMSE Comparison (Lower is Better)')
        axes[0, 1].grid(axis='x', alpha=0.3)

        # Add value labels
        for i, v in enumerate(rmse_scores):
            axes[0, 1].text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)

        # Plot 3: Cross-Validation R² Scores
        axes[1, 0].barh(models, cv_r2_means, color='lightgreen', edgecolor='darkgreen')
        axes[1, 0].set_xlabel('Cross-Validation R² Score')
        axes[1, 0].set_title('Cross-Validation R² Score Comparison')
        axes[1, 0].grid(axis='x', alpha=0.3)

        # Add value labels
        for i, v in enumerate(cv_r2_means):
            axes[1, 0].text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)

        # Plot 4: Actual vs Predicted for best model
        best_results = self.results[self.best_model]
        axes[1, 1].scatter(best_results['actual'], best_results['predictions'], alpha=0.6, color='purple')
        axes[1, 1].plot([0, 3], [0, 3], 'r--', lw=2, label='Perfect Prediction')
        axes[1, 1].set_xlabel('Actual Values')
        axes[1, 1].set_ylabel('Predicted Values')
        axes[1, 1].set_title(f'Actual vs Predicted - {self.best_model}')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        print("Visualization saved as 'model_comparison.png'")

        return fig

    def feature_importance_analysis(self):
        """Analyze feature importance for tree-based models"""
        print("\nFeature Importance Analysis...")

        tree_models = ['Random Forest', 'Gradient Boosting', 'XGBoost', 'Decision Tree']

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Feature Importance Analysis', fontsize=16, fontweight='bold')

        plot_idx = 0
        for model_name in tree_models:
            if model_name in self.models and model_name in self.results:
                try:
                    model = self.models[model_name]

                    if hasattr(model, 'feature_importances_'):
                        # Get feature names (assuming we have them stored)
                        feature_names = [f'Feature_{i}' for i in range(len(model.feature_importances_))]

                        # Create importance dataframe
                        importance_df = pd.DataFrame({
                            'feature': feature_names,
                            'importance': model.feature_importances_
                        }).sort_values('importance', ascending=True)

                        # Plot
                        row, col = plot_idx // 2, plot_idx % 2
                        axes[row, col].barh(importance_df['feature'].tail(10),
                                          importance_df['importance'].tail(10))
                        axes[row, col].set_title(f'{model_name} - Top 10 Features')
                        axes[row, col].set_xlabel('Importance')

                        plot_idx += 1

                except Exception as e:
                    print(f"Could not plot feature importance for {model_name}: {e}")

        # Hide unused subplots
        for i in range(plot_idx, 4):
            row, col = i // 2, i % 2
            axes[row, col].set_visible(False)

        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("Feature importance plot saved as 'feature_importance.png'")

    def run_complete_analysis(self):
        """Run the complete machine learning analysis"""
        print("ROOM OCCUPANCY COUNT PREDICTION - ML ANALYSIS")
        print("=" * 60)

        # Load and preprocess data
        X, y = self.load_and_preprocess_data()

        # Initialize models
        self.initialize_models()

        # Train and evaluate models
        self.train_and_evaluate_models(X, y)

        # Compare models
        comparison_df = self.compare_models()

        # Create visualizations
        self.create_visualizations()

        # Feature importance analysis
        self.feature_importance_analysis()

        print(f"\nAnalysis complete! Best performing model: {self.best_model}")
        print("Check 'model_comparison.png' and 'feature_importance.png' for visualizations")

        return comparison_df

def main():
    """Main function to run the analysis"""
    predictor = RoomOccupancyPredictor()
    results = predictor.run_complete_analysis()
    return predictor, results

if __name__ == "__main__":
    predictor, results = main()