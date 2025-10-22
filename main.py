import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

# Load models
lr_model = joblib.load('linear_regression_model.pkl')
rf_model = joblib.load('random_forest_model.pkl')
xgb_model = joblib.load('xgboost_model.pkl')

# Load training data for encoding
df_train = pd.read_csv('Bladder Machine Learning - Data_no_outliers.csv')
codes_to_remove = ['BC18AP', 'BD28BP', 'BJ14BP']
df_train = df_train[~df_train['Code'].isin(codes_to_remove)]
le = LabelEncoder()
df_train['Code_encoded'] = le.fit_transform(df_train['Code'])

def check_outliers(df):
    def detect_outliers_iqr(data, column):
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
        return outliers.index

    outlier_summary = []
    for code in df['Code'].unique():
        subset = df[df['Code'] == code]
        if len(subset) < 4:
            continue
        scrap_outliers_idx = detect_outliers_iqr(subset, 'Scrap (EA Bladder)')
        prod_outliers_idx = detect_outliers_iqr(subset, 'Prod Qty (EA Tire)')
        all_outliers_idx = scrap_outliers_idx.union(prod_outliers_idx)
        outlier_summary.append({
            'Code': code,
            'Total Data Points': len(subset),
            'Outliers': len(all_outliers_idx),
            'Outlier Rows': list(all_outliers_idx) if len(all_outliers_idx) > 0 else []
        })
    outlier_df = pd.DataFrame(outlier_summary)
    return outlier_df

def retrain_models(new_data_path):
    try:
        df_new = pd.read_csv(new_data_path)
        print(f"Loaded new data: {len(df_new)} rows")
        
        # Check outliers
        outlier_df = check_outliers(df_new)
        print("\nOutlier Summary:")
        print(outlier_df.to_string(index=False))
        has_outliers = outlier_df['Outliers'].sum() > 0
        if has_outliers:
            remove_outliers = input("Remove outliers? (y/n): ").strip().lower()
        else:
            print("No outliers detected.")
            remove_outliers = 'n'
        
        # Preprocess
        if remove_outliers == 'y':
            all_outlier_indices = []
            for _, row in outlier_df.iterrows():
                all_outlier_indices.extend(row['Outlier Rows'])
            df_new = df_new.drop(all_outlier_indices).reset_index(drop=True)
            print(f"Data after outlier removal: {len(df_new)} rows")
        
        codes_to_remove = ['BC18AP', 'BD28BP', 'BJ14BP']
        df_new = df_new[~df_new['Code'].isin(codes_to_remove)]
        
        le = LabelEncoder()
        df_new['Code_encoded'] = le.fit_transform(df_new['Code'])
        X_new = df_new[['Code_encoded', 'Month', 'Year', 'Prod Qty (EA Tire)']]
        y_new = df_new['Scrap (EA Bladder)']
        
        # Backup current models
        joblib.dump(lr_model, 'linear_regression_model.pkl.backup')
        joblib.dump(rf_model, 'random_forest_model.pkl.backup')
        joblib.dump(xgb_model, 'xgboost_model.pkl.backup')
        
        # Retrain all models
        lr_model.fit(X_new, y_new)
        rf_model.fit(X_new, y_new)
        xgb_model.fit(X_new, y_new)
        
        joblib.dump(lr_model, 'linear_regression_model.pkl')
        joblib.dump(rf_model, 'random_forest_model.pkl')
        joblib.dump(xgb_model, 'xgboost_model.pkl')
        print("All models (LR, RF, XGB) retrained and saved.")
        
        # Load original test data for comparison
        df_test = pd.read_csv('Bladder Machine Learning - Data_no_outliers.csv')
        df_test = df_test[~df_test['Code'].isin(codes_to_remove)]
        df_test['Code_encoded'] = le.transform(df_test['Code'])  # Use new encoder if needed
        X_test = df_test[['Code_encoded', 'Month', 'Year', 'Prod Qty (EA Tire)']]
        y_test = df_test['Scrap (EA Bladder)']
        
        # Predict with new models
        y_pred_lr_new = lr_model.predict(X_test)
        y_pred_rf_new = rf_model.predict(X_test)
        y_pred_xgb_new = xgb_model.predict(X_test)
        
        # Compare with old models
        old_lr = joblib.load('linear_regression_model.pkl.backup')
        old_rf = joblib.load('random_forest_model.pkl.backup')
        old_xgb = joblib.load('xgboost_model.pkl.backup')
        
        y_pred_lr_old = old_lr.predict(X_test)
        y_pred_rf_old = old_rf.predict(X_test)
        y_pred_xgb_old = old_xgb.predict(X_test)
        
        from sklearn.metrics import mean_absolute_error, r2_score
        def compare_metrics(y_true, y_pred_old, y_pred_new, name):
            mae_old = mean_absolute_error(y_true, y_pred_old)
            r2_old = r2_score(y_true, y_pred_old)
            mae_new = mean_absolute_error(y_true, y_pred_new)
            r2_new = r2_score(y_true, y_pred_new)
            print(f"{name} - Old: R² {r2_old:.4f}, MAE {mae_old:.2f}")
            print(f"{name} - New: R² {r2_new:.4f}, MAE {mae_new:.2f}")
            print(f"{name} - Improvement: R² {r2_new - r2_old:.4f}, MAE {mae_old - mae_new:.2f}")
        
        print("\nModel Comparison on Original Test Data:")
        compare_metrics(y_test, y_pred_lr_old, y_pred_lr_new, "Linear Regression")
        compare_metrics(y_test, y_pred_rf_old, y_pred_rf_new, "Random Forest")
        compare_metrics(y_test, y_pred_xgb_old, y_pred_xgb_new, "XGBoost")
        
    except Exception as e:
        print(f"Retrain error: {str(e)}")

def predict_scrap(model_name, code, month, year, prod_qty):
    try:
        model_dict = {'lr': lr_model, 'rf': rf_model, 'xgb': xgb_model}
        model = model_dict[model_name.lower()]
        code_encoded = le.transform([code])[0]
        input_data = np.array([[code_encoded, month, year, prod_qty]])
        prediction = model.predict(input_data)[0]
        return round(prediction, 2)
    except Exception as e:
        return f"Error: {str(e)}"

def evaluate_models():
    # Load test predictions
    df_pred = pd.read_csv('model_predictions.csv')
    y_true = df_pred['Actual Scrap']
    y_lr = df_pred['Pred LR']
    y_rf = df_pred['Pred RF']
    y_xgb = df_pred['Pred XGB']

    from sklearn.metrics import mean_absolute_error, r2_score
    def print_metrics(y_pred, name):
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        print(f"{name}: R² {r2:.4f}, MAE {mae:.2f}")

    print("Model Evaluation on Test Set:")
    print_metrics(y_lr, "Linear Regression")
    print_metrics(y_rf, "Random Forest")
    print_metrics(y_xgb, "XGBoost")

def weekly_projection():
    try:
        # Use monthly projection data
        df_monthly = pd.read_csv('monthly_scrap_projection.csv')
        
        weekly_projections = []
        for _, row in df_monthly.iterrows():
            monthly_scrap = row['Predicted Scrap']
            weekly_scrap = monthly_scrap / 4  # Simple: divide by 4 weeks
            for week in range(1, 5):
                weekly_projections.append({
                    'Code': row['Code'],
                    'Month': row['Month'],
                    'Year': row['Year'],
                    'Week': week,
                    'Avg Prod Qty': row['Avg Prod Qty'],
                    'Predicted Scrap': round(weekly_scrap, 2)
                })
        
        weekly_df = pd.DataFrame(weekly_projections)
        weekly_df = weekly_df.sort_values(by=['Code', 'Year', 'Month', 'Week'])
        
        print("Weekly Scrap Projection (based on monthly / 4):")
        print(weekly_df.head(20).to_string(index=False))  # Show sample
        
        weekly_df.to_csv('weekly_scrap_projection.csv', index=False)
        print("\nFull projections saved to 'weekly_scrap_projection.csv'")
    except Exception as e:
        print(f"Weekly projection error: {str(e)}")

def main():
    while True:
        print("\n=== Bladder ML Model CLI ===")
        print("1. Predict Scrap Quantity")
        print("2. Evaluate Models")
        print("3. Retrain Models with New Data")
        print("4. Monthly Scrap Projection")
        print("5. Weekly Scrap Projection")
        print("6. Exit")
        choice = input("Choose option: ").strip()

        if choice == '1':
            code = input("Enter Code (e.g., BE46AI): ").strip().upper()
            month = int(input("Enter Month (1-12): ").strip())
            year = int(input("Enter Year (e.g., 2024): ").strip())
            prod_qty = float(input("Enter Prod Qty (EA Tire): ").strip())
            model_choice = input("Choose model (lr/rf/xgb): ").strip().lower()
            pred = predict_scrap(model_choice, code, month, year, prod_qty)
            print(f"Predicted Scrap: {pred}")

        elif choice == '2':
            evaluate_models()

        elif choice == '3':
            path = input("Enter path to new data CSV: ").strip()
            retrain_models(path)

        elif choice == '4':
            monthly_projection()

        elif choice == '5':
            weekly_projection()

        elif choice == '6':
            print("Exiting...")
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
