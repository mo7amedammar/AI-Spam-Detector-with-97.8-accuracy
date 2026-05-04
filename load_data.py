import pandas as pd

df = pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['label', 'text'])

print("First 5 rows:")
print(df.head())

print("\nShape of dataset (rows, columns):")
print(df.shape)

print("\nHow many spam vs ham:")
print(df['label'].value_counts())

print("\nAny missing values?")
print(df.isnull().sum())

df.to_csv('data_loaded.csv', index=False)
print("\nDone! data_loaded.csv has been saved.")