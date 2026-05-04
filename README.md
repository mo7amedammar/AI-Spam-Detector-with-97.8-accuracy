# AI Spam Detector

A machine learning spam detector built with Python that classifies emails 
and SMS messages as spam or legitimate with **97.8% accuracy**.

## Results
- Accuracy: **97.8%**
- Spam Precision: **100%**
- Ham Recall: **100%**
- Trained on 5,572 real messages

## Built With
- Python
- Scikit-learn (Naive Bayes + TF-IDF)
- Pandas
- NLTK

## How To Run
1. Clone the repo
2. Install dependencies
```bash
pip install pandas scikit-learn nltk
```
3. Run files in order from 1 to 6
```bash
python load_data.py
python clean_text.py
python features.py
python train_model.py
python evaluate.py
python predict.py
```

## How It Works
1. **Load** raw SMS data
2. **Clean** text by removing stopwords, punctuation and numbers
3. **Extract features** using TF-IDF vectorization
4. **Train** a Naive Bayes classifier
5. **Evaluate** on unseen emails
6. **Predict** on brand new emails in real time