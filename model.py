import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import joblib

# Load data without outliers
df = pd.read_csv('Bladder Machine Learning - Data_no_outliers.csv')

# Remove specific codes: BC18AP, BD28BP, BJ14BP
codes_to_remove = ['BC18AP', 'BD28BP', 'BJ14BP']
df = df[~df['Code'].isin(codes_to_remove)]

print(f"Data shape after removing codes: {df.shape}")

# Prepare features and target
le = LabelEncoder()
df['Code_encoded'] = le.fit_transform(df['Code'])

X = df[['Code_encoded', 'Month', 'Year', 'Prod Qty (EA Tire)']]
y = df['Scrap (EA Bladder)']

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model 1: Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Model 2: Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Model 3: XGBoost
xgb = XGBRegressor(n_estimators=100, random_state=42)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)

# Evaluate models
def evaluate_model(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"\n{name} - Overall Test Set:")
    print(f"R²: {r2:.4f}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

evaluate_model(y_test, y_pred_lr, "Linear Regression")
evaluate_model(y_test, y_pred_rf, "Random Forest")
evaluate_model(y_test, y_pred_xgb, "XGBoost")

# Test on September data (Month=9)
sept_test = X_test[X_test['Month'] == 9]
if not sept_test.empty:
    y_test_sept = y_test.loc[sept_test.index]
    y_pred_lr_sept = lr.predict(sept_test)
    y_pred_rf_sept = rf.predict(sept_test)
    y_pred_xgb_sept = xgb.predict(sept_test)

    print("\n--- Test on September Data ---")
    evaluate_model(y_test_sept, y_pred_lr_sept, "Linear Regression (Sep)")
    evaluate_model(y_test_sept, y_pred_rf_sept, "Random Forest (Sep)")
    evaluate_model(y_test_sept, y_pred_xgb_sept, "XGBoost (Sep)")

    # Coverage: % predictions within ±20% of actual
    def coverage(y_true, y_pred, tolerance=0.2):
        lower = y_true * (1 - tolerance)
        upper = y_true * (1 + tolerance)
        within = ((y_pred >= lower) & (y_pred <= upper)).sum()
        return within / len(y_true) * 100

    cov_lr = coverage(y_test_sept, y_pred_lr_sept)
    cov_rf = coverage(y_test_sept, y_pred_rf_sept)
    cov_xgb = coverage(y_test_sept, y_pred_xgb_sept)
    print(f"Coverage (±20%): LR {cov_lr:.1f}%, RF {cov_rf:.1f}%, XGB {cov_xgb:.1f}%")

else:
    print("No September data in test set.")

# Test on August data (Month=8)
aug_test = X_test[X_test['Month'] == 8]
if not aug_test.empty:
    y_test_aug = y_test.loc[aug_test.index]
    y_pred_lr_aug = lr.predict(aug_test)
    y_pred_rf_aug = rf.predict(aug_test)
    y_pred_xgb_aug = xgb.predict(aug_test)

    print("\n--- Test on August Data ---")
    evaluate_model(y_test_aug, y_pred_lr_aug, "Linear Regression (Aug)")
    evaluate_model(y_test_aug, y_pred_rf_aug, "Random Forest (Aug)")
    evaluate_model(y_test_aug, y_pred_xgb_aug, "XGBoost (Aug)")

# Save models
joblib.dump(lr, 'linear_regression_model.pkl')
joblib.dump(rf, 'random_forest_model.pkl')
joblib.dump(xgb, 'xgboost_model.pkl')
print("\nModels saved: linear_regression_model.pkl, random_forest_model.pkl, xgboost_model.pkl")

# Save predictions
predictions_df = X_test.copy()
predictions_df['Actual Scrap'] = y_test
predictions_df['Pred LR'] = y_pred_lr
predictions_df['Pred RF'] = y_pred_rf
predictions_df['Pred XGB'] = y_pred_xgb
predictions_df['Code'] = le.inverse_transform(predictions_df['Code_encoded'])
predictions_df.to_csv('model_predictions.csv', index=False)
print("Predictions saved to 'model_predictions.csv'")
