import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import pickle

df = pd.read_csv('data_cleaned.csv')

df['label'] = df['label'].map({'ham': 0, 'spam': 1})

df['clean_text'] = df['clean_text'].fillna('')

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Total emails:", X.shape[0])
print("Total words tracked:", X.shape[1])
print("\nTraining set size:", X_train.shape[0])
print("Testing set size:", X_test.shape[0])
print("\nSpam in training set:", y_train.sum())
print("Ham in training set:", (y_train == 0).sum())

with open('spam_model/vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("\nDone! Vectorizer saved.")