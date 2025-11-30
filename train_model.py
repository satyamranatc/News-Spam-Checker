import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from src.text_processing import clean_text

os.makedirs('models', exist_ok=True)

data = {
    'text': [
        "Breaking: Aliens land in New York City! Government hides truth.",
        "Scientists discover new cure for cancer using lemon juice.",
        "You won a lottery! Click here to claim your prize.",
        "The stock market crashed today due to unexpected inflation reports.",
        "NASA launches new satellite to monitor climate change.",
        "Local elections to be held next month, candidates announced.",
        "10 shocking secrets doctors don't want you to know!",
        "President signs new bill into law regarding healthcare.",
        "Apple releases new iPhone with revolutionary features.",
        "Free money! Send this to 10 friends to get $1000.",
        "Study shows drinking water is good for health.",
        "Global warming effects seen in Arctic ice melt.",
        "Celebrity scandal: Famous actor seen with secret lover.",
        "Government is spying on you through your microwave.",
        "New restaurant opens in downtown, offering free meals today.",
        "Tech giant announces layoffs amidst economic downturn.",
        "Football team wins championship after thrilling match.",
        "Miracle diet pill makes you lose 10kg in 2 days!",
        "Education minister proposes changes to school curriculum.",
        "Police arrest suspect in bank robbery case."
    ],
    'label': [
        'Fake', 'Fake', 'Fake', 'Real', 'Real', 'Real', 'Fake', 'Real', 'Real', 'Fake',
        'Real', 'Real', 'Fake', 'Fake', 'Fake', 'Real', 'Real', 'Fake', 'Real', 'Real'
    ]
}

def train_and_save_model():
    print("Loading data...")
    df = pd.DataFrame(data)
    
    print("Cleaning text...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['cleaned_text'])
    y = df['label']
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training model...")
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
    print(classification_report(y_test, y_pred))
    
    print("Saving model and vectorizer...")
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    with open('models/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
        
    print("Done!")

if __name__ == "__main__":
    train_and_save_model()
