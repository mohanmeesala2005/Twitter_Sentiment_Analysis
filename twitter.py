import numpy as np
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import nltk
import pickle

# Download stopwords if not already present
nltk.download('stopwords')

# Load dataset
column_names = ['target', 'id', 'date', 'flag', 'user', 'text']
df = pd.read_csv('./dataset/twitter_data.csv', names=column_names, encoding='ISO-8859-1')

# Replace target value 4 with 1 (positive sentiment)
df.replace({'target': {4: 1}}, inplace=True)

# Stemming function
def stemming(text):
    port_stem = PorterStemmer()
    stemmed_text = re.sub('[^a-zA-Z]', ' ', text)
    stemmed_text = stemmed_text.lower()
    stemmed_text = stemmed_text.split()
    stemmed_text = [port_stem.stem(word) for word in stemmed_text if word not in stopwords.words('english')]
    stemmed_text = ' '.join(stemmed_text)
    return stemmed_text

# Apply stemming to the text column
df['stemmed_text'] = df['text'].apply(stemming)

# Prepare features and labels
X = df['stemmed_text'].values
Y = df['target'].values

# Split the data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, stratify=Y, test_size=0.2, random_state=2)

# Vectorization

# Vectorization
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Model training
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)

# Accuracy on training data
X_train_predictions = model.predict(X_train)
training_data_accuracy = accuracy_score(Y_train, X_train_predictions)
print("Accuracy on training data:", training_data_accuracy)

# Accuracy on test data
X_test_predictions = model.predict(X_test)
test_data_accuracy = accuracy_score(Y_test, X_test_predictions)
print("Accuracy on test data:", test_data_accuracy)

# Save the model

# Save the model and vectorizer
model_filename = 'twitter.pkl'
vectorizer_filename = 'vectorizer.pkl'
pickle.dump(model, open(model_filename, 'wb'))
pickle.dump(vectorizer, open(vectorizer_filename, 'wb'))

# Load the model and test prediction

# Load the model and vectorizer for inference
def load_model_and_vectorizer():
    loaded_model = pickle.load(open('twitter.pkl', 'rb'))
    loaded_vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
    return loaded_model, loaded_vectorizer

# Function to preprocess and predict sentiment for a new tweet
def predict_sentiment(text):
    loaded_model, loaded_vectorizer = load_model_and_vectorizer()
    # Use the same stemming as training
    def stemming(text):
        port_stem = PorterStemmer()
        stemmed_text = re.sub('[^a-zA-Z]', ' ', text)
        stemmed_text = stemmed_text.lower()
        stemmed_text = stemmed_text.split()
        stemmed_text = [port_stem.stem(word) for word in stemmed_text if word not in stopwords.words('english')]
        stemmed_text = ' '.join(stemmed_text)
        return stemmed_text
    processed = stemming(text)
    vectorized = loaded_vectorizer.transform([processed])
    prediction = loaded_model.predict(vectorized)
    return 'Positive Tweet' if prediction[0] == 1 else 'Negative Tweet'

# Example usage:
if __name__ == "__main__":
    # Example prediction
    user_input = input("Enter a tweet: ")
    print("Prediction:", predict_sentiment(user_input))
