import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
df = pd.read_csv('Bladder Machine Learning - Data.csv')

# Group by Code and compute correlation for each
correlations = {}
for code in df['Code'].unique():
    subset = df[df['Code'] == code]
    corr = subset['Scrap (EA Bladder)'].corr(subset['Prod Qty (EA Tire)'])
    correlations[code] = corr

# Create a DataFrame for correlations
corr_df = pd.DataFrame(list(correlations.items()), columns=['Bladder Code', 'Correlation'])
corr_df = corr_df.sort_values(by='Correlation', ascending=False).reset_index(drop=True)

# Print the correlation table
print("Correlation between Scrap Quantity and Production Quantity for each Bladder Code:")
print(corr_df.to_string(index=False))

# Select top, mid, bottom for visualization
n = len(corr_df)
top = corr_df.iloc[0]
mid = corr_df.iloc[n//2]
bottom = corr_df.iloc[-1]

# Function to plot scatter
def plot_scatter(code, title):
    subset = df[df['Code'] == code]
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=subset, x='Prod Qty (EA Tire)', y='Scrap (EA Bladder)')
    plt.title(title)
    plt.xlabel('Production Quantity (EA Tire)')
    plt.ylabel('Scrap Quantity (EA Bladder)')
    plt.grid(True)
    plt.savefig(f'scatter_{code}.png')
    plt.close()

# Plot for top, mid, bottom
plot_scatter(top['Bladder Code'], f'Top Correlation: {top["Bladder Code"]} (Corr: {top["Correlation"]:.2f})')
plot_scatter(mid['Bladder Code'], f'Mid Correlation: {mid["Bladder Code"]} (Corr: {mid["Correlation"]:.2f})')
plot_scatter(bottom['Bladder Code'], f'Bottom Correlation: {bottom["Bladder Code"]} (Corr: {bottom["Correlation"]:.2f})')
