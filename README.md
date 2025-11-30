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
