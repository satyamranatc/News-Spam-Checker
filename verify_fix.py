import pickle
from src.text_processing import clean_text

def test_model():
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)

    test_cases = [
        ("I won a jackpot in poker and you can too!", "Fake"),  # Failed before
        ("The stock market closed higher today.", "Real"),      # Should be Real
        ("Prime Minister inaugurated the new bridge.", "Real"), # Should be Real
        ("Lose 20kg in 2 days with this trick!", "Fake")       # Should be Fake
    ]

    print("Running Verification Tests...")
    for text, expected in test_cases:
        cleaned = clean_text(text)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        status = "PASS" if pred == expected else "FAIL"
        print(f"[{status}] Text: '{text}' -> Predicted: {pred} (Expected: {expected})")

if __name__ == "__main__":
    test_model()
