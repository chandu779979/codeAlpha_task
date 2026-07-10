"""
chatbot.py
----------
Core chatbot logic for the FAQ Chatbot project.

Responsibilities:
1. Load the FAQ dataset from faq_data.json.
2. Preprocess text (tokenization, stopword removal, lemmatization) using NLTK.
3. Convert questions into TF-IDF vectors using Scikit-learn.
4. Match a user's question to the most relevant FAQ using Cosine Similarity.

No LLMs, no external APIs, and no trained ML/DL models are used.
Only classic NLP preprocessing + TF-IDF + Cosine Similarity.
"""

import json
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def download_nltk_resources():
    """
    Ensure all required NLTK resources are available.
    Downloads them quietly if they are not already present.
    """
    resources = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for path, package in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


class FAQChatbot:
    """
    A simple retrieval-based FAQ chatbot.

    Given a set of FAQ question-answer pairs, it preprocesses the questions,
    vectorizes them using TF-IDF, and matches new user questions to the most
    similar FAQ question using cosine similarity.
    """

    def __init__(self, faq_path: str = "faq_data.json", similarity_threshold: float = 0.2):
        """
        Initialize the chatbot by loading FAQ data and preparing the TF-IDF matrix.

        Args:
            faq_path: Path to the JSON file containing FAQ question-answer pairs.
            similarity_threshold: Minimum cosine similarity score required to
                consider a match "confident". Below this, a fallback message
                is returned instead.
        """
        download_nltk_resources()

        self.similarity_threshold = similarity_threshold
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

        self.faq_data = self._load_faq_data(faq_path)
        self.questions = [item["question"] for item in self.faq_data]
        self.answers = [item["answer"] for item in self.faq_data]

        # Preprocess all FAQ questions once at startup.
        self.processed_questions = [self._preprocess(q) for q in self.questions]

        # Fit TF-IDF vectorizer on the preprocessed FAQ questions.
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.processed_questions)

    @staticmethod
    def _load_faq_data(faq_path: str):
        """Load FAQ question-answer pairs from a JSON file."""
        with open(faq_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _preprocess(self, text: str) -> str:
        """
        Preprocess a piece of text using NLTK:
        1. Lowercase the text.
        2. Tokenize into words.
        3. Remove punctuation and stopwords.
        4. Lemmatize each remaining token.

        Args:
            text: Raw input text.

        Returns:
            A cleaned, space-joined string of lemmatized tokens.
        """
        text = text.lower()
        tokens = word_tokenize(text)

        cleaned_tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in string.punctuation and token not in self.stop_words
        ]

        return " ".join(cleaned_tokens)

    def get_best_answer(self, user_question: str):
        """
        Find the FAQ answer that best matches the user's question.

        Args:
            user_question: The question typed by the user.

        Returns:
            A tuple of (answer, matched_question, similarity_score).
            If no good match is found, answer is a fallback message.
        """
        if not user_question or not user_question.strip():
            return (
                "Please enter a question so I can help you.",
                None,
                0.0,
            )

        processed_input = self._preprocess(user_question)

        # Transform user question using the already-fitted TF-IDF vectorizer.
        user_vector = self.vectorizer.transform([processed_input])

        # Compute cosine similarity between the user question and all FAQ questions.
        similarities = cosine_similarity(user_vector, self.tfidf_matrix).flatten()

        best_index = similarities.argmax()
        best_score = similarities[best_index]

        if best_score < self.similarity_threshold:
            return (
                "Sorry, I couldn't find a relevant answer to your question. "
                "Please try rephrasing it.",
                None,
                best_score,
            )

        return self.answers[best_index], self.questions[best_index], best_score
