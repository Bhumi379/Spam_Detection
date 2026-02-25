from flask import Flask, render_template, request
import joblib
import re
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
import nltk

# Download stopwords if not already downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

app = Flask(__name__)

# Load the trained model and vectorizer
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("vectorizer.pkl")

# Initialize stemmer and stopwords
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    Preprocess text the same way as in data_preprocessing.py
    - Remove non-alphabetic characters
    - Convert to lowercase
    - Remove stopwords
    - Apply stemming
    """
    # Remove non-alphabetic characters
    text = re.sub('[^a-zA-Z]', ' ', text)
    
    # Convert to lowercase and split
    text = text.lower().split()
    
    # Apply stemming and remove stopwords
    text = [ps.stem(word) for word in text if word not in stop_words]
    
    # Join back to string
    return ' '.join(text)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get raw message from form
    raw_message = request.form['message']
    
    # Preprocess the message (same as training data)
    cleaned_message = preprocess_text(raw_message)
    
    # Transform using TF-IDF
    message_vec = tfidf.transform([cleaned_message])
    
    # Get spam probability (second column)
    proba = model.predict_proba(message_vec)[0][1]
    
    # You can adjust the threshold (0.6 means 60% confidence required for spam)
    if proba > 0.6:
        result = f"❌ Spam Message ({proba*100:.2f}% confidence)"
        color = "text-red-400"
    else:
        result = f"✅ Not Spam ({(1-proba)*100:.2f}% confidence)"
        color = "text-green-400"
    
    return render_template('index.html', prediction=result, color=color)

if __name__ == '__main__':
    app.run(debug=True)
