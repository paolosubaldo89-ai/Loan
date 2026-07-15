import pandas as pd

df = pd.read_csv('loan.csv')
print(df.head().to_string())
print('\nColumns:', list(df.columns))
print('\nShape:', df.shape)
print('\nDtypes:\n', df.dtypes)
print('\nMissing values:\n', df.isna().sum())
print('\nTarget counts:\n', df.iloc[:, -1].value_counts(dropna=False))
