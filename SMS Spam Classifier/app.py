import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer  # fixed typo

# Initialize stemmer
ps = PorterStemmer()

nltk.download('punkt')
nltk.download('stopwords')

# Ensure necessary NLTK data is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

# Function to preprocess text
def transform_text(text):
    # 1. Lowercase the text
    text = text.lower()
    # 2. Tokenize the text
    text = nltk.word_tokenize(text)

    y = []
    # 3. Remove non-alphanumeric characters
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    # 4. Remove stopwords and punctuation
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    # 5. Apply stemming
    for i in text:
        y.append(ps.stem(i))

    # 6. Join words back into a single string
    return " ".join(y)

# Load vectorizer and model
tfidf = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))

# Streamlit UI
st.title("Email/SMS Spam Classifier")

# Input box
input_sms = st.text_input("Enter the message")

if st.button('Predict'):  # process only when user enters text

    # 1. Preprocess
    transformed_sms = transform_text(input_sms)
    # 2. Vectorize
    vector_input = tfidf.transform([transformed_sms])
    # 3. Predict
    result = model.predict(vector_input)[0]
    # 4. Display
    if result == 1:
        st.write("Spam")
    else:
        st.write("Not Spam")
