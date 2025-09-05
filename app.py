import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import nltk


# Load model and vectorizer
model = pickle.load(open('twitter.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# Stemming function (must match training)
def stemming(text):
    port_stem = PorterStemmer()
    stemmed_text = re.sub('[^a-zA-Z]', ' ', text)
    stemmed_text = stemmed_text.lower()
    stemmed_text = stemmed_text.split()
    stemmed_text = [port_stem.stem(word) for word in stemmed_text if word not in stopwords.words('english')]
    stemmed_text = ' '.join(stemmed_text)
    return stemmed_text

# Streamlit UI
st.title('Twitter Sentiment Analysis')

user_input = st.text_area('Enter a tweet:')

if st.button('Analyze'):
    processed = stemming(user_input)
    vectorized = vectorizer.transform([processed])
    prediction = model.predict(vectorized)
    sentiment = 'Positive Tweet' if prediction[0] == 1 else 'Negative Tweet'
    st.write(f'Sentiment: **{sentiment}**')
