
# =====================================================
# PROJECT: UNEMPLOYMENT ANALYSIS IN INDIA
# STEPS 1, 2, 3 AND 4
# =====================================================

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# STEP 2: LOAD DATASET

df = pd.read_csv(
    r"C:\Users\azmeer\Desktop\code alpha internship\unemployement project\dataset\Unemployment in India.csv"
)

print("Original Dataset:")
print(df.head())

print("\nDataset Information:")
print(df.info())


# STEP 3: DATA CLEANING

# Clean column names
df.columns = df.columns.str.strip()

# Replace whitespace-only cells with NaN
df.replace(r'^\s*$', np.nan, regex=True, inplace=True)

# Remove completely empty rows
df.dropna(how='all', inplace=True)

# Clean text columns
df['Region'] = df['Region'].str.strip()
df['Frequency'] = df['Frequency'].str.strip()
df['Area'] = df['Area'].str.strip()

# Convert Date into datetime
df['Date'] = pd.to_datetime(
    df['Date'].str.strip(),
    dayfirst=True,
    errors='coerce'
)

# Convert numerical columns
numeric_columns = [
    'Estimated Unemployment Rate (%)',
    'Estimated Employed',
    'Estimated Labour Participation Rate (%)'
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicates
print("\nDuplicates:", df.duplicated().sum())

# Final dataset information
print("\nFinal Shape:", df.shape)
print(df.info())

# Save cleaned dataset
df.to_csv('cleaned_unemployment.csv', index=False)


# STEP 4: EXPLORATORY DATA ANALYSIS (EDA)

# Average unemployment
average_unemployment = df[
    'Estimated Unemployment Rate (%)'
].mean()

print("\nAverage Unemployment:", average_unemployment)


# State-wise unemployment
state_unemployment = df.groupby('Region')[
    'Estimated Unemployment Rate (%)'
].mean().sort_values(ascending=False)

print("\nState-wise Unemployment:")
print(state_unemployment)

# State-wise visualization
plt.figure(figsize=(12, 7))

state_unemployment.plot(kind='bar', color='orange')

plt.title('Average Unemployment Rate by State')
plt.xlabel('States')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()


# Lowest unemployment states
lowest_unemployment = state_unemployment.sort_values(
    ascending=True
)

print("\nFive States with Lowest Unemployment:")
print(lowest_unemployment.head(5))


# Rural vs Urban analysis
area_unemployment = df.groupby('Area')[
    'Estimated Unemployment Rate (%)'
].mean()

print("\nRural vs Urban:")
print(area_unemployment)

plt.figure(figsize=(8, 5))

area_unemployment.plot(kind='bar', color=['green', 'blue'])

plt.title('Rural vs Urban Unemployment')
plt.xlabel('Area')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# Monthly unemployment analysis
monthly_unemployment = df.groupby('Date')[
    'Estimated Unemployment Rate (%)'
].mean()

print("\nMonthly Unemployment:")
print(monthly_unemployment)

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_unemployment.index,
    monthly_unemployment.values,
    marker='o'
)

plt.title('Unemployment Trend in India (2019-2020)')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()


# Correlation analysis
correlation = df[numeric_columns].corr()

print("\nCorrelation:")
print(correlation)

plt.figure(figsize=(9, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    linewidths=0.5
)

plt.title('Correlation Between Variables')
plt.tight_layout()
plt.show()


# STEP 5: COVID-19 IMPACT ANALYSIS

# Classify dates into periods

def classify_period(date):

    if date < pd.Timestamp('2020-03-01'):
        return 'Before COVID'

    elif date < pd.Timestamp('2020-06-01'):
        return 'COVID Period'

    else:
        return 'June 2020'


df['Period'] = df['Date'].apply(classify_period)

print("\nDate Classification:")
print(df[['Date', 'Period']].head())


# Compare unemployment by period

period_analysis = df.groupby('Period')[
    'Estimated Unemployment Rate (%)'
].mean()

print("\nUnemployment by Period:")
print(period_analysis)


# Visualize period comparison

plt.figure(figsize=(9, 5))

period_analysis.plot(kind='bar', color='orange')

plt.title('Unemployment Before and During COVID')
plt.xlabel('Period')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# Monthly COVID analysis
# THIS VARIABLE WAS MISSING IN YOUR ORIGINAL CODE

monthly_covid = df.groupby('Date')[
    'Estimated Unemployment Rate (%)'
].mean()

print("\nMonthly COVID Analysis:")
print(monthly_covid)


# Find highest unemployment month

highest_month = monthly_covid.idxmax()
highest_rate = monthly_covid.max()

print("\nHighest Unemployment Month:", highest_month)
print("Highest Unemployment Rate:", highest_rate)


# COVID-19 trend visualization

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_covid.index,
    monthly_covid.values,
    marker='o',
    linewidth=2
)

plt.axvline(
    pd.Timestamp('2020-03-01'),
    linestyle='--',
    label='COVID Period Begins'
)

plt.title('COVID-19 Impact on Unemployment in India')
plt.xlabel('Month')
plt.ylabel('Unemployment Rate (%)')

plt.legend()
plt.grid(True)
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# State-wise COVID analysis

covid_data = df[df['Period'] == 'COVID Period'].copy()

state_covid = covid_data.groupby('Region')[
    'Estimated Unemployment Rate (%)'
].mean().sort_values(ascending=False)

print("\nState Unemployment During COVID:")
print(state_covid)


# Top 10 states

plt.figure(figsize=(12, 6))

state_covid.head(10).plot(kind='bar', color='tomato')

plt.title('Top 10 States by Unemployment During COVID')
plt.xlabel('States')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Rural vs Urban during COVID

area_covid = covid_data.groupby('Area')[
    'Estimated Unemployment Rate (%)'
].mean()

print("\nRural vs Urban During COVID:")
print(area_covid)


plt.figure(figsize=(8, 5))

area_covid.plot(kind='bar', color=['green', 'blue'])

plt.title('Rural vs Urban Unemployment During COVID')
plt.xlabel('Area')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# Percentage increase calculation

before_covid = period_analysis['Before COVID']
during_covid = period_analysis['COVID Period']

percentage_increase = (
    (during_covid - before_covid) / before_covid
) * 100

print("\nPercentage Increase in Unemployment:")
print(round(percentage_increase, 2), "%")


# SAVE FINAL DATASET

df.to_csv('final_unemployment_analysis.csv', index=False)

print("\nPROJECT ANALYSIS COMPLETED SUCCESSFULLY!")
