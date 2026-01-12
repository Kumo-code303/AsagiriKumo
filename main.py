import nltk
import re
import string  
# Download required NLTK resources (run once)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

#input text
text = "My name is Van, I’m 300 years old. Yen is my best friend, we always go college together even eating and hang out."
print("Original Text:")
print(text)

#Tokenization
tokens = word_tokenize(text)
print("TOKENS:\n", tokens)
print("-" * 60)

#Lowercasing
lower_tokens = [token.lower() for token in tokens]
print("LOWERCASED TOKENS:\n", lower_tokens)
print("-" * 60)

#stopword removal
stop_words = set(stopwords.words('english'))
filtered_tokens = [token for token in lower_tokens if token not in stop_words]
print("FILTERED TOKENS (Stopwords Removed):\n", filtered_tokens)
print("-" * 60)

#Punctuation removal
puntuation_table = str.maketrans('', '', string.punctuation)
punctuation_free_tokens = [token.translate(puntuation_table) for token in filtered_tokens if token.translate(puntuation_table)]
print("PUNCTUATION FREE TOKENS:\n", punctuation_free_tokens)
print("-" * 60)

#Stemming
stemmer = PorterStemmer()
stemmed_tokens = [stemmer.stem(token) for token in punctuation_free_tokens]
print("STEMMED TOKENS:\n", stemmed_tokens)
print("-" * 60)

#Lemmatization
lemmatizer = WordNetLemmatizer()
lemmatized_tokens = [lemmatizer.lemmatize(token) for token in punctuation_free_tokens]
print("LEMMATIZED TOKENS:\n", lemmatized_tokens)
print("-" * 60)

#text normalization function
def normalize_text(input_text):
    # Tokenization
    tokens = word_tokenize(input_text)
    # Lowercasing
    lower_tokens = [token.lower() for token in tokens]
    # Stopword removal
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [token for token in lower_tokens if token not in stop_words]
    # Punctuation removal
    punctuation_table = str.maketrans('', '', string.punctuation)
    punctuation_free_tokens = [token.translate(puntuation_table) for token in filtered_tokens if token.translate(puntuation_table)]
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in punctuation_free_tokens]
    
    return lemmatized_tokens
print("NORMALIZED TEXT:\n", normalize_text(text))
print("-" * 60)