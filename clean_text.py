import pandas as pd
import re
from nltk.corpus import stopwords

df = pd.read_csv('data_loaded.csv')

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

df['clean_text'] = df['text'].apply(clean_text)

print("Before cleaning:")
print(df['text'][2])

print("\nAfter cleaning:")
print(df['clean_text'][2])

df.to_csv('data_cleaned.csv', index=False)
print("\n✅ Done! data_cleaned.csv has been saved.")