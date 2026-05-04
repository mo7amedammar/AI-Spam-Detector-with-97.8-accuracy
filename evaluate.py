import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

df = pd.read_csv('data_cleaned.csv')

df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Fill empty cells
df['clean_text'] = df['clean_text'].fillna('')

# Rebuild TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with open('spam_model/model.pkl', 'rb') as f:
    model = pickle.load(f)

y_pred = model.predict(X_test)

print("ACCURACY:")
print(accuracy_score(y_test, y_pred) * 100, "%")

print("\nDETAILED REPORT:")
print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))