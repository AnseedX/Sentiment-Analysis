import streamlit as st
import joblib
import os
import re
import nltk
import numpy as np
from scipy.sparse import hstack
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize, sent_tokenize

# Setup NLTK data path if needed (though usually fine in venv)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

# Set page configuration
st.set_page_config(page_title="Mental Health Sentiment Analyzer", page_icon="🧠")

# Define Preprocessing Functions
def remove_patterns(text):
    # Remove URLs
    text = re.sub(r'http[s]?://\S+', '', text)
    # Remove markdown-style links
    text = re.sub(r'\[.*?\]\(.*?\)', '', text)
    # Remove handles (that start with '@')
    text = re.sub(r'@\w+', '', text)
    # Remove punctuation and other special characters
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

def preprocess_text(text):
    # Calculations on original text (as per notebook)
    # Note: Notebook calculated extracted features on 'original_statement' 
    # before cleaning, roughly. Or on the raw data load.
    # We will compute on the raw input string.
    num_chars = len(text)
    num_sents = len(sent_tokenize(text))
    
    # Text Cleaning
    text_lower = text.lower()
    text_cleaned = remove_patterns(text_lower)
    
    # Tokenization
    tokens = word_tokenize(text_cleaned)
    
    # Stemming
    stemmer = PorterStemmer()
    stemmed_tokens = [stemmer.stem(word) for word in tokens]
    
    # Rejoin for TF-IDF Vectorizer
    # The vectorizer was trained on a pandas Series of strings
    processed_text = " ".join(stemmed_tokens)
    
    return processed_text, num_chars, num_sents

# Function to load common assets (cached for performance)
@st.cache_resource
def load_assets():
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    lbl_enc = joblib.load('label_encoder.pkl')
    return vectorizer, lbl_enc

# Function to load a specific model (cached)
@st.cache_resource
def load_model(model_filename):
    try:
        return joblib.load(model_filename)
    except Exception as e:
        return None

try:
    vectorizer, lbl_enc = load_assets()
except Exception as e:
    st.error(f"Error loading assets: {e}. Please ensure 'tfidf_vectorizer.pkl' and 'label_encoder.pkl' are in the directory.")
    st.stop()

st.title("🧠 Mental Health Sentiment Analyzer")
st.write("This application analyzes text to predict emotional states using various Machine Learning models.")

# Sidebar for Model Selection
st.sidebar.header("Configuration")
model_options = {
    "Logistic Regression": "logistic_regression_model.pkl",
    "Bernoulli Naive Bayes": "bernoulli_naive_bayes_model.pkl"
}

selected_model_name = st.sidebar.selectbox("Choose a Model", list(model_options.keys()))
selected_model_filename = model_options[selected_model_name]

# User Input
user_input = st.text_area("How are you feeling today?", height=150, placeholder="I'm feeling a bit anxious about work and tired...")

if st.button("Analyze"):
    if not user_input.strip():
        st.warning("Please enter some text to analyze.")
    else:
        try:
            # 1. Feature Engineering
            processed_text, num_chars, num_sents = preprocess_text(user_input)
            
            # 2. Transform text to TF-IDF features
            tfidf_features = vectorizer.transform([processed_text])
            
            # 3. Create numerical features matrix (shape 1,2)
            numerical_features = np.array([[num_chars, num_sents]])
            
            # 4. Stack features
            final_features = hstack([tfidf_features, numerical_features])
            
            # 5. Load and Predict
            model = load_model(selected_model_filename)
            
            if model is None:
                st.error(f"Failed to load model file '{selected_model_filename}'. It might be corrupted or incompatible.")
            else:
                prediction_numeric = model.predict(final_features)
                prediction_label = lbl_enc.inverse_transform(prediction_numeric)
                
                confidence = "N/A"
                # Try to get probability if supported
                if hasattr(model, "predict_proba"):
                    try:
                        probs = model.predict_proba(final_features)
                        confidence = f"{np.max(probs)*100:.2f}%"
                    except:
                        pass

                st.success(f"**Predicted State:** {prediction_label[0]}")
                if confidence != "N/A":
                    st.caption(f"Confidence: {confidence}")
                st.info(f"Analysis performed using **{selected_model_name}** model.\n\n"
                        f"Features detected: {num_chars} chars, {num_sents} sentences.")
            
        except Exception as e:
            st.error(f"An error occurred during analysis: {e}")
            import traceback
            st.code(traceback.format_exc())

st.markdown("---")
st.markdown("*Note: This tool is for educational purposes and should not replace professional medical advice.*")
