import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
nltk.download('stopwords')

# 1️⃣ Load dataset
data = pd.read_csv("spam.csv", encoding="latin-1")[['Category', 'Message']]
data.columns = ['label', 'text']

# 2️⃣ Clean text
ps = PorterStemmer()
corpus = []
for msg in data['text']:
    msg = re.sub('[^a-zA-Z]', ' ', msg)
    msg = msg.lower().split()
    msg = [ps.stem(word) for word in msg if word not in stopwords.words('english')]
    corpus.append(' '.join(msg))
data['clean_text'] = corpus

# 3️⃣ Save cleaned data (optional)
data.to_csv("cleaned_spam.csv", index=False)
print(data.head())