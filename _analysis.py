import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
df = pd.read_csv('Bladder Machine Learning - Data.csv')

# Function to detect outliers using IQR
def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers, lower_bound, upper_bound

# Analyze outliers per Code for Scrap and Prod Qty
outlier_summary = []

for code in df['Code'].unique():
    subset = df[df['Code'] == code]
    if len(subset) < 4:  # Need at least some data for IQR
        continue

    # Outliers for Scrap
    scrap_outliers, scrap_lb, scrap_ub = detect_outliers_iqr(subset, 'Scrap (EA Bladder)')
    scrap_outlier_count = len(scrap_outliers)

    # Outliers for Prod Qty
    prod_outliers, prod_lb, prod_ub = detect_outliers_iqr(subset, 'Prod Qty (EA Tire)')
    prod_outlier_count = len(prod_outliers)

    outlier_summary.append({
        'Code': code,
        'Total Data Points': len(subset),
        'Scrap Outliers': scrap_outlier_count,
        'Scrap Outlier Values': scrap_outliers['Scrap (EA Bladder)'].tolist() if scrap_outlier_count > 0 else [],
        'Prod Outliers': prod_outlier_count,
        'Prod Outlier Values': prod_outliers['Prod Qty (EA Tire)'].tolist() if prod_outlier_count > 0 else []
    })

# Convert to DataFrame
outlier_df = pd.DataFrame(outlier_summary)
outlier_df = outlier_df.sort_values(by='Scrap Outliers', ascending=False).reset_index(drop=True)

# Print summary
print("Outlier Analysis per Bladder Code (using IQR method):")
print("Only codes with outliers are shown in detail.")
print(outlier_df[outlier_df['Scrap Outliers'] > 0 | outlier_df['Prod Outliers'] > 0].to_string(index=False))

# Overall summary
total_codes_with_outliers = len(outlier_df[outlier_df['Scrap Outliers'] > 0 | outlier_df['Prod Outliers'] > 0])
print(f"\nTotal codes with outliers: {total_codes_with_outliers}")
print(f"Total codes analyzed: {len(outlier_df)}")
