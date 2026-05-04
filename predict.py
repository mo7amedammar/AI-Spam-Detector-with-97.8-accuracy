import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
import re
from nltk.corpus import stopwords

# Load saved model and vectorizer
with open('spam_model/model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('spam_model/vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Same cleaning function from step 2
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

# Prediction function
def predict_spam(email):
    cleaned = clean_text(email)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    probability = model.predict_proba(vectorized)[0]

    print("\nEmail:", email)
    print("Cleaned:", cleaned)
    print("Prediction:", "SPAM" if prediction == 1 else "HAM")
    print(f"Confidence: Ham {probability[0]*100:.1f}% | Spam {probability[1]*100:.1f}%")
    print("-" * 60)

# Test with different emails
predict_spam("Congratulations! You won a free iPhone! Click here now to claim your prize!")
predict_spam("Hey bro are we still meeting for lunch tomorrow?")
predict_spam("WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!")
predict_spam("Can you send me the notes from today's class?")
predict_spam("Free entry in our weekly competition to win FA Cup tickets!")