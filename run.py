import pandas as pd

# Load World Bank population dataset
pop = pd.read_csv("data/raw/API_SP.POP.TOTL_DS2_en_csv_v2_710420.csv", skiprows=4)

# Keep only required columns
pop = pop.melt(id_vars=["Country Name","Country Code","Indicator Name","Indicator Code"], var_name="year", value_name="population")
pop = pop.drop(columns=["Indicator Name","Indicator Code"])
pop["year"] = pd.to_numeric(pop["year"], errors="coerce")
pop = pop.dropna()

# Rename columns to match
pop.rename(columns={'Country Code': 'ISO3', 'year': 'Year', 'population': 'Population'}, inplace=True)

# Save cleaned demographics file
pop.to_csv("data/raw/demographics.csv", index=False)
