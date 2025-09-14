# 01_data_prep.ipynb
# ----------------------------------
# Climate Change & Air Quality Impact on Health
# Step 1: Data Collection, Cleaning, and Preprocessing
# ----------------------------------

import pandas as pd
import numpy as np


# Force encoding that handles 0x94 (Windows-1252)
who_air = pd.read_csv("data/raw/who_air_quality.csv", encoding="latin1")
gbd = pd.read_csv("data/raw/gbd_burden.csv")
demographics = pd.read_csv("data/raw/demographics.csv")  # World Bank/WHO demographics

# Melt GBD data to long format
id_vars = ['Country/Territory', 'Code', 'Year']
value_vars = [col for col in gbd.columns if col not in id_vars]
gbd = gbd.melt(id_vars=id_vars, value_vars=value_vars, var_name='Cause', value_name='Deaths')
gbd.rename(columns={'Country/Territory': 'Location', 'Code': 'ISO3'}, inplace=True)
gbd['DALYs'] = 0
gbd['Attributable_Deaths'] = 0

print("WHO Air data shape:", who_air.shape)
print("GBD data shape:", gbd.shape)
print("Demographics shape:", demographics.shape)

# Preview WHO dataset
who_air.head()

# --------------------------
# 2. Inspect & clean WHO Air Quality dataset
# --------------------------
# Keep relevant columns only
who_air = who_air[['WHO Country Name', 'ISO3', 'Measurement Year', 'PM2.5 (?g/m3)', 'PM10 (?g/m3)', 'NO2 (?g/m3)']]
# Rename columns for consistency
who_air.rename(columns={
    'WHO Country Name': 'Country',
    'Measurement Year': 'Year',
    'PM2.5 (?g/m3)': 'PM25',
    'PM10 (?g/m3)': 'PM10',
    'NO2 (?g/m3)': 'NO2'
}, inplace=True)

# Handle missing values
print("Missing values:\n", who_air.isna().sum())
who_air = who_air.dropna(subset=['PM25'])  # drop rows missing PM2.5

# Remove negative/implausible values
who_air = who_air[who_air['PM25'] >= 0]

# --------------------------
# 3. Inspect & clean GBD burden dataset
# --------------------------
gbd = gbd[['Location', 'ISO3', 'Year', 'Cause', 'Deaths', 'DALYs', 'Attributable_Deaths']]

# Filter respiratory causes only
resp_causes = ['Chronic Respiratory Diseases',
               'Lower Respiratory Infections']
gbd = gbd[gbd['Cause'].isin(resp_causes)]

# Aggregate to country-year
gbd = gbd.groupby(['ISO3','Year']).agg({
    'Deaths':'sum',
    'DALYs':'sum',
    'Attributable_Deaths':'sum'
}).reset_index()
gbd.rename(columns={'Deaths':'Resp_Deaths',
                    'DALYs':'Resp_DALYs',
                    'Attributable_Deaths':'Resp_PM25_Attrib'}, inplace=True)

# --------------------------
# 4. Merge WHO + GBD + Demographics
# --------------------------
merged = who_air.merge(gbd, on=['ISO3','Year'], how='inner')
merged = merged.merge(demographics, on=['ISO3','Year'], how='left')

print("Merged dataset shape:", merged.shape)
merged.head()

# --------------------------
# 5. Feature engineering
# --------------------------
# Create deaths per 100k
merged['Resp_Deaths_per_100k'] = merged['Resp_Deaths'] / merged['Population'] * 100000

# Log transform GDP
# merged['Log_GDP_pc'] = np.log1p(merged['GDP_per_capita'])  # GDP not available in demographics

# Rolling 3-year average of PM2.5 per country
merged = merged.sort_values(['ISO3','Year'])
merged['PM25_3yr_avg'] = merged.groupby('ISO3')['PM25'].transform(lambda x: x.rolling(3, min_periods=1).mean())

# --------------------------
# 6. Save cleaned dataset
# --------------------------
merged.to_csv("data/processed/analysis_dataset.csv", index=False)
print("Saved cleaned dataset to data/processed/analysis_dataset.csv")
