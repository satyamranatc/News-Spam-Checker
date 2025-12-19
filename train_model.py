import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from src.text_processing import clean_text

os.makedirs('models', exist_ok=True)

import random

def generate_fake_data(num_samples=2000):
    """Generates synthetic fake news/spam data."""
    print(f"Generating {num_samples} synthetic fake/spam samples...")
    
    templates = [
        "You have won a {prize}! Click here to claim your reward.",
        "Lose {weight}kg in {time} with this one weird trick! Doctors hate her!",
        "Make ${amount} from home every day using this secret {method}.",
        "Breaking: {celebrity} caught in scandalous video! Watch before it's deleted!",
        "The government is hiding {secret} from you! Wake up before it's too late!",
        "Aliens have landed in {city} and are meeting with {official}.",
        "Urgent: Your {account} has been suspended. Verify your identity immediately.",
        "Drink {substance} to cure {disease} instantly! Big Pharma doesn't want you to know.",
        "Congratulations! You are the {number}th visitor. You win a {device}!",
        "Invest in {crypto} now and turn ${small_amount} into ${large_amount} overnight!",
        "Secret leaked: {politician} is actually a {entity} in disguise.",
        "Scientists confirm that {event} will happen next week.",
        "Download this app to hack into any {service} account for free!",
        "I won a jackpot in {game} and you can too! Play now!",
        "Exclusive: The truth about {topic} finally revealed!",
    ]
    
    fillers = {
        "prize": ["iPhone 15", "Walmart Gift Card", "$1,000,000", "Luxury Car", "Holiday Trip"],
        "weight": ["10", "20", "15", "30", "5"],
        "time": ["1 week", "2 days", "1 month", "24 hours"],
        "amount": ["500", "1000", "5000", "10,000"],
        "method": ["crypto bot", "trading strategy", "loophole", "app"],
        "celebrity": ["Famous Actor", "Pop Star", "Politician", "Athlete"],
        "secret": ["the cure for cancer", "free energy", "evidence of aliens", "the flat earth map"],
        "city": ["New York", "London", "Paris", "Tokyo", "Washington DC"],
        "official": ["the President", "the UN Secretary", "Elon Musk", "Bill Gates"],
        "account": ["Bank Account", "PayPal", "Netflix", "Amazon"],
        "substance": ["lemon juice", "vinegar", "baking soda", "this tea"],
        "disease": ["cancer", "diabetes", "heart disease", "COVID-19"],
        "number": ["1,000,000", "999,999", "100th", "5000th"],
        "device": ["iPad", "Laptop", "Smartphone", "Gaming Console"],
        "crypto": ["Bitcoin", "Ethereum", "Dogecoin", "Shiba Inu"],
        "small_amount": ["100", "50", "10"],
        "large_amount": ["10,000", "1 million", "50,000"],
        "politician": ["President", "Prime Minister", "Senator", "Mayor"],
        "entity": ["lizard person", "alien", "robot", "clone"],
        "event": ["the apocalypse", "a massive earthquake", "a solar flare", "economic collapse"],
        "service": ["WhatsApp", "Facebook", "Instagram", "Bank"],
        "game": ["poker", "slots", "roulette", "blackjack"],
        "topic": ["Area 51", "the moon landing", "JFK assassination", "COVID vaccine"],
    }
    
    data = []
    for _ in range(num_samples):
        template = random.choice(templates)
        filled_text = template
        for key, values in fillers.items():
            if "{" + key + "}" in filled_text:
                filled_text = filled_text.replace("{" + key + "}", random.choice(values))
        data.append(filled_text)
        
    return pd.DataFrame({'text': data, 'label': 'Fake'})

def load_data(filepath='news_dataset.csv'):
    print(f"Loading real news from {filepath}...")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    
    # Load original CSV
    df_csv = pd.read_csv(filepath)
    
    # Filter ONLY for REAL news (ignoring the flawed 'FAKE' class which is fact-checking)
    # The original dataset uses 'REAL' and 'FAKE' (caps) or mixed. Normalizing first.
    df_csv.dropna(subset=['text', 'label'], inplace=True)
    df_csv['label'] = df_csv['label'].map({'REAL': 'Real', 'FAKE': 'Fake', 'Real': 'Real', 'Fake': 'Fake'})
    
    df_real = df_csv[df_csv['label'] == 'Real'].copy()
    # Truncate real news to first 300 characters to match length of casual fake news/spam
    # This prevents the model from learning "Long text = Real" bias
    df_real['text'] = df_real['text'].str[:300]
    print(f"Loaded {len(df_real)} 'Real' news samples from CSV (truncated to 300 chars).")
    
    # Generate Synthetic FAKE Data
    df_fake = generate_fake_data(num_samples=len(df_real)) # Balance the dataset
    
    # Combine
    df_final = pd.concat([df_real, df_fake], ignore_index=True)
    
    # Shuffle
    df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Final dataset shape: {df_final.shape}")
    print(f"Label distribution:\n{df_final['label'].value_counts()}")
    
    return df_final

def train_and_save_model():
    try:
        df = load_data()
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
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
