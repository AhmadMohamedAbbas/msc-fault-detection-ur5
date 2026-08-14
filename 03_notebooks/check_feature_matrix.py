import pandas as pd
df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144.parquet')
print("Total columns:", len(df.columns))
print("\nLast 6 columns:", df.columns[-6:].tolist())
print("\nfault_type values:", df['fault_type'].unique())
print("\nseverity values:", df['severity'].unique())
print("\nsource values:", df['source'].unique())
print("\nlabel sample vs fault_type sample:")
print(df[['label','fault_type','severity','source']].head())
