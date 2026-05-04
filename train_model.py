import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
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

model = MultinomialNB()
model.fit(X_train, y_train)

print("Model trained successfully!")
print("Training on:", X_train.shape[0], "emails")

with open('spam_model/model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model saved to spam_model/model.pkl")