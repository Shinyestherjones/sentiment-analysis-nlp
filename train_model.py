import pandas as pd
import numpy as np
import joblib
import os
import nltk
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('punkt')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

def get_training_data():
    data = {
        'text': [
            # POSITIVE (30 samples)
            "This product is absolutely amazing and exceeded all my expectations!",
            "I love this so much, it changed my life for the better",
            "Outstanding quality, will definitely recommend to all my friends",
            "Best purchase I have ever made, totally worth every penny",
            "Incredible experience, the team was super helpful and friendly",
            "Fantastic results, I am so happy with this service",
            "Great product, works perfectly and arrived on time",
            "Wonderful customer service, they went above and beyond",
            "Excellent quality and very fast delivery, highly satisfied",
            "This is the best thing I have bought this year, absolutely love it",
            "Super impressed with the performance, it exceeded all expectations",
            "Very happy with my purchase, the quality is top notch",
            "Amazing service and great value for money, will buy again",
            "Brilliant design and functionality, really enjoying using it",
            "Outstanding performance, very satisfied customer here",
            "The product is really good and works as described",
            "I am thrilled with this purchase, it is perfect",
            "Great experience overall, would highly recommend to everyone",
            "This exceeded my expectations by a mile, absolutely brilliant",
            "Lovely product, exactly what I was looking for, very pleased",
            "Good quality material and fast shipping, very happy",
            "Works great and looks beautiful, exactly as described",
            "I feel so happy and grateful for this amazing product",
            "The service was superb and the staff was incredibly kind",
            "Highly recommend this to anyone looking for quality",
            "Very efficient and reliable, best service I have used",
            "The app is so intuitive and easy to use, love it",
            "Perfect in every way, cannot imagine life without it now",
            "Delightful experience from start to finish, truly wonderful",
            "Top quality product that delivers on every promise",

            # NEGATIVE (30 samples)
            "This is absolutely terrible, worst product I have ever bought",
            "Completely disappointed, nothing works as advertised at all",
            "Waste of money, the quality is extremely poor and cheap",
            "Horrible experience, the customer service was rude and unhelpful",
            "Do not buy this, it broke after just one day of use",
            "Very dissatisfied with the service, will never use again",
            "The product arrived damaged and smelled very bad",
            "Terrible quality, fell apart immediately after opening",
            "Awful experience from beginning to end, totally unacceptable",
            "I hate this product so much, it ruined my day completely",
            "Very disappointed, this is nothing like what was described",
            "Worst purchase ever, lost my money completely",
            "Completely broken on arrival, very frustrated and angry",
            "Dreadful service, they ignored all my complaints for weeks",
            "Extremely poor quality, not worth even a single penny",
            "This product is garbage, I want a full refund immediately",
            "Failed to work from day one, absolute waste of time",
            "Really bad experience, the product is totally useless",
            "Disgusting quality, not what was shown in the pictures at all",
            "Terrible, broke immediately and customer service was no help",
            "I regret buying this so much, total disappointment",
            "This is a scam, the product is nothing like described",
            "Furious with this purchase, demanded a refund right away",
            "Zero stars if I could, absolutely the worst product ever",
            "Shocking quality, this is completely unacceptable",
            "It never worked at all, lost money and gained frustration",
            "Complete rubbish, avoid this product at all costs",
            "Badly made and poorly designed, a waste of everyone's time",
            "Broken within hours, customer support was completely useless",
            "This is a disaster of a product, deeply regret buying it",

            # NEUTRAL (30 samples)
            "The product is okay, nothing special about it really",
            "It is average, does the job but nothing impressive",
            "Delivery was on time, the product is standard quality",
            "It is fine for what it is, nothing to write home about",
            "The service was acceptable, met basic expectations",
            "Product is decent, works as expected, nothing more",
            "Arrived as described, neutral about the overall experience",
            "It does what it says on the tin, adequate performance",
            "Neither particularly impressed nor disappointed overall",
            "Standard product, meets the basic requirements sufficiently",
            "The quality is middle of the road, neither good nor bad",
            "An average experience, would consider buying again maybe",
            "Product works fine but does not stand out in any way",
            "Typical service, no complaints but nothing to celebrate",
            "The item is as expected, reasonably priced for what it is",
            "OK product overall, does not exceed or disappoint much",
            "Fair enough, the product works and shipping was regular",
            "Nothing special, just an average purchase experience",
            "The product is functional and meets basic needs adequately",
            "Reasonable quality for the price, meets expectations only",
            "Got what I ordered, no surprises either way",
            "Average quality for an average price, nothing special",
            "The service was okay, handled my request without issues",
            "It is passable, not thrilled but not upset either",
            "Regular product, nothing unique or disappointing about it",
            "Neutral experience, the product works as advertised",
            "The packaging was fine and the product is ordinary",
            "Middle of the road quality, does the job adequately",
            "Standard experience, nothing memorable about it at all",
            "An unremarkable product that does its basic function",
        ],
        'label': [2]*30 + [0]*30 + [1]*30  # 2=Positive, 0=Negative, 1=Neutral
    }
    return pd.DataFrame(data)

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.keep_words = {'not', 'no', 'never', 'nothing', 'neither', 'very', 'too', 'so', 'most', 'more', 'less', 'but', 'however', 'although', 'though'}
        self.stop_words -= self.keep_words

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = ' '.join(text.split())
        tokens = text.split()
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens if word not in self.stop_words and len(word) > 2]
        return ' '.join(tokens)

def train_model():
    print("="*60)
    print("  SENTIMENT ANALYSIS - MODEL TRAINING")
    print("="*60)
    
    print("\n[1/5] Loading training data...")
    df = get_training_data()
    print(f"      Total samples: {len(df)}")
    print(f"      Positive: {sum(df['label']==2)} | Neutral: {sum(df['label']==1)} | Negative: {sum(df['label']==0)}")
    
    print("\n[2/5] Preprocessing text...")
    preprocessor = TextPreprocessor()
    df['cleaned_text'] = df['text'].apply(preprocessor.clean_text)
    
    X = df['cleaned_text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"      Train: {len(X_train)} | Test: {len(X_test)}")
    
    print("\n[3/5] Creating TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,3), min_df=1, max_df=0.95, sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print("\n[4/5] Training models...")
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        'LinearSVC': LinearSVC(max_iter=2000, C=1.0, random_state=42),
        'Naive Bayes': MultinomialNB(alpha=0.1)
    }
    
    best_model = None
    best_acc = 0
    
    print("\n      Model Evaluation:")
    print("      " + "-"*40)
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average='weighted')
        print(f"      {name:<20} Acc: {acc:.4f}  F1: {f1:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_model = model
    
    print(f"\n      ✅ Best Model Accuracy: {best_acc:.4f}")
    
    best_preds = best_model.predict(X_test_vec)
    print("\n" + classification_report(y_test, best_preds, target_names=['Negative', 'Neutral', 'Positive']))
    
    print("\n[5/5] Saving model files...")
    os.makedirs('model', exist_ok=True)
    joblib.dump(best_model, 'model/sentiment_model.pkl')
    joblib.dump(vectorizer, 'model/vectorizer.pkl')
    joblib.dump(preprocessor, 'model/preprocessor.pkl')
    print("      ✅ Saved: model/sentiment_model.pkl")
    print("      ✅ Saved: model/vectorizer.pkl")
    print("      ✅ Saved: model/preprocessor.pkl")
    
    print("\n" + "="*60)
    print("  ✅ TRAINING COMPLETE!")
    print("="*60)

if __name__ == '__main__':
    train_model()
