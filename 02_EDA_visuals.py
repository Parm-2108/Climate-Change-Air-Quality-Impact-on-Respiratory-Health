# 02_EDA_visuals.ipynb
# ----------------------------------
# Exploratory Data Analysis & Visualization
# ----------------------------------

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# --------------------------
# 1. Load processed dataset
# --------------------------
df = pd.read_csv("data/processed/analysis_dataset.csv")
print(df.shape)
df.head()

# --------------------------
# 2. Summary statistics
# --------------------------
print(df.describe())

# Distribution of PM2.5
plt.figure(figsize=(8,4))
sns.histplot(df['PM25'], kde=True)
plt.title("Distribution of PM2.5 (µg/m³)")
plt.xlabel("PM2.5")
plt.show()

# --------------------------
# 3. Correlation heatmap
# --------------------------
num_cols = ['PM25','PM25_3yr_avg','Resp_Deaths_per_100k',
            'GDP_per_capita','Smoking_Prevalence','Population']
plt.figure(figsize=(8,6))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation heatmap")
plt.show()

# --------------------------
# 4. Scatter plots
# --------------------------
plt.figure(figsize=(8,6))
sns.regplot(x='PM25', y='Resp_Deaths_per_100k', data=df,
            scatter_kws={'alpha':0.5}, line_kws={'color':'black'})
plt.title("PM2.5 vs Respiratory Deaths per 100k")
plt.xlabel("PM2.5 (µg/m³)")
plt.ylabel("Respiratory deaths per 100k")
plt.show()

# --------------------------
# 5. Time trends
# --------------------------
# Example: India trend
india = df[df['ISO3']=='IND']
plt.figure(figsize=(10,5))
sns.lineplot(x='Year', y='PM25', data=india, label="PM2.5")
sns.lineplot(x='Year', y='Resp_Deaths_per_100k', data=india, label="Resp Deaths per 100k", color="red")
plt.title("India: PM2.5 vs Respiratory Deaths Over Time")
plt.legend()
plt.show()

# --------------------------
# 6. Regional comparisons (boxplot)
# --------------------------
plt.figure(figsize=(10,6))
sns.boxplot(x='Region', y='PM25', data=df)
plt.title("PM2.5 by Region")
plt.xticks(rotation=45)
plt.show()
