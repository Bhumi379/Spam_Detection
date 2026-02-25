import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# 1️⃣ Load the cleaned data
data = pd.read_csv("cleaned_spam.csv")

# 2️⃣ Convert text to numerical features with improved TF-IDF settings
# - max_features=5000: Increase from 3000 to 5000 for more vocabulary coverage
# - ngram_range=(1,2): Add bigrams for better context detection
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
data['clean_text'] = data['clean_text'].fillna('')
X = tfidf.fit_transform(data['clean_text']).toarray()
y = data['label'].map({'ham': 0, 'spam': 1})

# 3️⃣ Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4️⃣ Train the Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# 5️⃣ Evaluate the model
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 6️⃣ Save model and vectorizer
joblib.dump(model, "spam_model.pkl")
joblib.dump(tfidf, "vectorizer.pkl")

print("\n✅ Model training complete! Saved as 'spam_model.pkl' and 'vectorizer.pkl'")
print(f"📊 TF-IDF Features: {len(tfidf.get_feature_names_out())}")
