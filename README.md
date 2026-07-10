# FAQ Chatbot

A simple, rule-based FAQ chatbot that matches a user's question to the most
relevant question in a predefined FAQ dataset using **TF-IDF** and
**Cosine Similarity**. No LLMs, external APIs, or trained ML/DL models are
used — only classic NLP preprocessing (NLTK) and Scikit-learn's TF-IDF
vectorizer.

## Features

- Small FAQ dataset (question-answer pairs) stored in `faq_data.json`.
- Text preprocessing with NLTK: tokenization, stopword removal, lemmatization.
- Question matching using Scikit-learn's `TfidfVectorizer` and
  `cosine_similarity`.
- Simple Streamlit UI: enter a question, click a button, see the answer.

## Project Structure

```
faq-chatbot/
│── app.py            # Streamlit UI
│── faq_data.json      # FAQ dataset (question-answer pairs)
│── chatbot.py         # Preprocessing, TF-IDF, and similarity matching logic
│── requirements.txt   # Python dependencies
│── README.md          # Project documentation
│── .gitignore
```

## Requirements

- Python 3.8+
- pip

## Installation

1. Clone or download this repository:

   ```bash
   git clone <your-repository-url>
   cd faq-chatbot
   ```

2. (Optional but recommended) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   The required NLTK data packages (`punkt`, `punkt_tab`, `stopwords`,
   `wordnet`, `omw-1.4`) are downloaded automatically the first time you run
   the app, so no manual NLTK download step is required.

## Running the App

Start the Streamlit app with:

```bash
streamlit run app.py
```

This will open the chatbot in your default web browser (usually at
`http://localhost:8501`).

## How to Use

1. Type a question into the text box (e.g. *"How do I track my order?"*).
2. Click the **Get Answer** button.
3. The best matching answer from the FAQ dataset is displayed, along with
   the matched FAQ question and similarity score (expandable section).
4. You can also expand **View all FAQ questions** to see everything the
   chatbot currently knows about.

## How It Works

1. **Preprocessing (NLTK):** Both the FAQ questions and the user's question
   are lowercased, tokenized, stripped of punctuation and stopwords, and
   lemmatized.
2. **Vectorization (Scikit-learn):** All preprocessed FAQ questions are
   converted into TF-IDF vectors when the app starts.
3. **Matching (Cosine Similarity):** The user's preprocessed question is
   converted into a TF-IDF vector using the same fitted vectorizer, and its
   cosine similarity is computed against every FAQ question vector. The FAQ
   with the highest similarity score is returned as the answer.
4. If the highest similarity score is below a small threshold, the chatbot
   responds with a fallback message asking the user to rephrase their
   question.

## Customizing the FAQ Dataset

To add, remove, or edit FAQs, simply edit `faq_data.json`. Each entry must
follow this format:

```json
{
  "question": "Your question here?",
  "answer": "Your answer here."
}
```

Restart the Streamlit app after editing the file for changes to take effect.
