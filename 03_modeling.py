# 03_modeling.py / notebook
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

# ---------------------
# 1. Load preprocessed CSV (from SQL export)
# ---------------------
df = pd.read_csv('data/processed/analysis_table_with_rolling.csv', parse_dates=False)
# expected columns: country_iso, country, year, mean_pm25, pm25_3yr_avg, resp_deaths, resp_dalys, population, gdp_per_capita, smoking_prev

# quick snapshot
print(df.shape)
df.head()

# ---------------------
# 2. Basic cleaning
# ---------------------
# drop rows missing key variables
df = df.dropna(subset=['mean_pm25', 'resp_deaths', 'population'])
# create per-100k rates
df['resp_deaths_per_100k'] = df['resp_deaths'] / df['population'] * 100000

# log transform skewed covariates
df['log_gdp_pc'] = np.log1p(df['gdp_per_capita'])

# ---------------------
# 3. EDA & plots
# ---------------------
# distribution of PM2.5
plt.figure(figsize=(8,4))
sns.histplot(df['mean_pm25'].dropna(), kde=True)
plt.title('Distribution of mean PM2.5 (µg/m³)')
plt.xlabel('Mean PM2.5')
plt.show()

# scatter: PM2.5 vs respiratory deaths per 100k
plt.figure(figsize=(8,6))
sns.regplot(x='mean_pm25', y='resp_deaths_per_100k', data=df, scatter_kws={'alpha':0.5}, line_kws={'color':'black'})
plt.xlabel('Mean PM2.5 (µg/m³)')
plt.ylabel('Respiratory deaths per 100k')
plt.title('PM2.5 vs Respiratory Death Rate (scatter + reg line)')
plt.show()

# correlation heatmap (select numeric columns)
num_cols = ['mean_pm25','pm25_3yr_avg','resp_deaths_per_100k','gdp_per_capita','smoking_prev','population']
plt.figure(figsize=(8,6))
sns.heatmap(df[num_cols].corr(method='pearson'), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Pearson correlations')
plt.show()

# ---------------------
# 4. Correlation stats (Pearson and Spearman)
# ---------------------
from scipy.stats import pearsonr, spearmanr
x = df['mean_pm25']
y = df['resp_deaths_per_100k']
print('Pearson r, p:', pearsonr(x, y))
print('Spearman rho, p:', spearmanr(x, y))

# ---------------------
# 5. Multiple linear regression controlling confounders
# ---------------------
features = ['mean_pm25','log_gdp_pc','smoking_prev','population']
X = df[features]
y = df['resp_deaths_per_100k']

# train-test split — ensure temporal leakage is controlled; simple random split below:
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

print('Linear Regression metrics:')
print('MAE:', mean_absolute_error(y_test, y_pred))
print('RMSE:', np.sqrt(mean_squared_error(y_test, y_pred)))
print('R2:', r2_score(y_test, y_pred))

# coefficient table
coef_df = pd.DataFrame({'feature': features, 'coef': lr.coef_})
print(coef_df)

# ---------------------
# 6. Random Forest (non-linear) with simple CV
# ---------------------
rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print('Random Forest metrics:')
print('MAE:', mean_absolute_error(y_test, y_pred_rf))
print('RMSE:', np.sqrt(mean_squared_error(y_test, y_pred_rf)))
print('R2:', r2_score(y_test, y_pred_rf))

# feature importance (permutation)
perm = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
imp_df = pd.DataFrame({'feature': X_test.columns, 'importance_mean': perm.importances_mean})
imp_df.sort_values('importance_mean', ascending=False, inplace=True)
print(imp_df)

# ---------------------
# 7. Time-series cross validation (if modeling across years)
# ---------------------
# If you want to avoid leakage by time, use TimeSeriesSplit per country or grouped CV
tscv = TimeSeriesSplit(n_splits=5)
# Example: cross_val_score with linear regression
scores = cross_val_score(lr, X, y, cv=5, scoring='r2')
print('CV R2 scores:', scores, 'mean:', scores.mean())

# ---------------------
# 8. Save model and results
# ---------------------
import joblib
joblib.dump(rf, 'models/rf_resp_death_model.pkl')
coef_df.to_csv('outputs/lr_coefficients.csv', index=False)
imp_df.to_csv('outputs/rf_feature_importance.csv', index=False)
