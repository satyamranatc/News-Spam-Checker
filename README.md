# News Spam Checker

This project is a machine learning-based application designed to classify news articles as either "Real" or "Fake/Spam". It leverages Natural Language Processing (NLP) techniques and a Logistic Regression model to analyze text content. The application provides a user-friendly interface built with Streamlit, allowing users to verify news credibility via URL, raw text input, or image upload.

## Project Overview

The core functionality relies on a supervised machine learning pipeline. The system is trained on a dataset of labeled news articles. When a user provides input, the system preprocesses the text, converts it into numerical vectors using TF-IDF (Term Frequency-Inverse Document Frequency), and feeds it into the trained model to predict the likelihood of the news being real or fake.

## detailed File Descriptions

### 1. train_model.py

This script is responsible for the machine learning pipeline.

- **Data Loading**: It loads a dataset of news articles (currently a synthetic dataset for demonstration).
- **Preprocessing**: It applies text cleaning functions to remove noise (URLs, HTML tags, punctuation).
- **Vectorization**: It uses `TfidfVectorizer` to convert text data into numerical features. This limits the vocabulary to the top 5000 most frequent words to optimize performance.
- **Training**: It splits the data into training and testing sets and trains a Logistic Regression classifier.
- **Evaluation**: It prints accuracy metrics and a classification report to the console.
- **Serialization**: Finally, it saves the trained model (`model.pkl`) and the vectorizer (`vectorizer.pkl`) to the `models/` directory for later use by the application.

### 2. app.py

This is the main entry point for the Streamlit web application.

- **Initialization**: It loads the pre-trained model and vectorizer from the `models/` directory.
- **User Interface**: It defines the layout, including custom CSS styling for a clean look and tabs for different input methods (URL, Text, Image).
- **Prediction Logic**: It contains the `predict_news` function, which cleans the user input, transforms it using the loaded vectorizer, and returns the model's prediction.
- **Input Handling**:
  - **URL Tab**: Uses `src.utils.get_text_from_url` to scrape text from a given link.
  - **Text Tab**: Accepts direct text input from the user.
  - **Image Tab**: Uses `src.utils.get_text_from_image` to perform OCR on uploaded images.

### 3. src/utils.py

This module contains helper functions for data extraction.

- **get_text_from_url(url)**: Utilizes the `newspaper3k` library to download and parse the main content of a news article from a URL.
- **get_text_from_image(image_file)**: Utilizes `pytesseract` (a wrapper for Google's Tesseract-OCR) and `Pillow` to extract text from image files.

### 4. src/text_processing.py

This module handles text cleaning to ensure consistent input for the model.

- **clean_text(text)**: Performs several operations:
  - Converts text to lowercase.
  - Removes URLs and HTML tags.
  - Removes punctuation and special characters.
  - Normalizes whitespace.

## Criteria for Classification

This model distinguishes between **Real News** and **Fake/Spam** based on the following characteristics.

### REAL News

- **Sources**: Published by reputable news organizations (Reuters, AP, BBC, The Hindu, etc.).
- **Tone**: Neutral, objective, and informative.
- **Content**: Verifiable facts, quotes from officials, specific dates and locations.
- **Structure**: Standard journalistic format (headline, dateline, lead paragraph).

### FAKE / SPAM News

The "Fake" class encompasses several types of non-credible content:

1.  **Promotional / Spam**: Messages promising free money, prizes, or miracle products.
2.  **Clickbait**: Exaggerated headlines designed to shock or provoke (e.g., "You won't believe...").
3.  **Pseudoscience**: Unverified medical claims, miracle cures, or anti-science rhetoric.
4.  **Fabricated / Conspiracy**: Completely made-up stories, often political or sensationalist, without credible sources.

## Examples

### Real News Examples

1.  "The stock market closed higher today as tech shares led the rally, with the S&P 500 gaining 1.2%."
2.  "Prime Minister Modi inaugurated the new metro line in Pune, emphasizing the government's commitment to urban infrastructure."
3.  "NASA's latest rover has successfully collected rock samples from the Jezero Crater on Mars."
4.  "The European Union announced new regulations on carbon emissions to combat climate change."
5.  "Local health officials reported a decline in flu cases this week compared to last month."
6.  "The Reserve Bank of India kept the repo rate unchanged at 6.5% for the fourth consecutive meeting."
7.  "Researchers at Oxford University have published a new study on the effects of sleep deprivation."
8.  "Heavy rains caused waterlogging in several parts of Mumbai, disrupting local train services."
9.  "The United Nations Security Council held an emergency meeting to discuss the crisis in Sudan."
10. "Apple unveiled its new lineup of MacBook Pro laptops featuring the M3 chip."

### Fake / Spam Examples

1.  **Spam**: "CONGRATULATIONS! You have won a $10,000 Walmart Gift Card! Click here to claim now!"
2.  **Spam**: "Lose 20kg in 1 week with this one weird trick! Doctors hate her!"
3.  **Spam**: "Make $5000 from home every day using this secret crypto bot. limited time offer!"
4.  **Spam**: "Urgent: Your bank account has been suspended. Update your details immediately or lose your funds."
5.  **Clickbait**: "This celebrity's secret leaked video will shock you! Watch before it's deleted!"
6.  **Pseudoscience**: "Drink this lemon mixture to cure cancer instantly! Big Pharma is hiding this."
7.  **Conspiracy**: "The government is using 5G towers to control your thoughts. Wake up!"
8.  **Fabricated**: "Aliens have landed in New York and are meeting with the President secretly."
9.  **Fabricated**: "Breaking: The moon has actually disappeared and NASA is projecting a hologram."
10. **Spam**: "I won a jackpot in poker and you can too! Download this app to win millions instantly!"
11. **Clickbait**: "10 shocking secrets about your favorite politicians that will ruin your childhood."
12. **Spam**: "Your computer is infected with a virus! Call this toll-free number for immediate tech support."

## Code Execution Flow

### Phase 1: Model Training     

Before the app can run, the model must be trained.

1. **Execution**: User runs `python train_model.py`.
2. **Process**: The script processes the raw data, trains the Logistic Regression model, and evaluates it.
3. **Output**: Two files are generated in the `models/` folder: `model.pkl` (the classifier) and `vectorizer.pkl` (the feature extractor).

### Phase 2: Application Runtime

1. **Startup**: User runs `streamlit run app.py`.
2. **Loading**: The app starts and immediately attempts to load `models/model.pkl` and `models/vectorizer.pkl`. If these are missing, it displays an error instructing the user to run the training script.
3. **Interaction**:
   - The user selects a tab (e.g., "Check by Text").
   - The user enters data and clicks the "Check" button.
4. **Processing**:
   - The app calls the relevant utility function (e.g., extracting text from a URL).
   - The raw text is passed to `clean_text` in `src/text_processing.py`.
   - The cleaned text is transformed into a vector using the loaded `vectorizer`.
   - The vector is passed to the `model` for prediction.
5. **Result**: The prediction ("Real" or "Fake") is displayed on the screen with a success or error message style.

## Installation and Setup

1. **Prerequisites**: Ensure Python is installed. You also need Tesseract OCR installed on your system for image features.

   - macOS: `brew install tesseract`
   - Windows: Download the installer from the official GitHub.
   - Linux: `sudo apt-get install tesseract-ocr`

2. **Install Dependencies**:

   pip install -r requirements.txt

3. **Train the Model**:

   python train_model.py

4. **Run the App**:

   streamlit run app.py

## Dependencies

- **streamlit**: For building the web interface.
- **scikit-learn**: For machine learning algorithms and vectorization.
- **pandas & numpy**: For data manipulation.
- **newspaper3k**: For article scraping.
- **pytesseract**: For Optical Character Recognition (OCR).
- **Pillow**: For image processing.
- **beautifulsoup4**: For HTML parsing.
