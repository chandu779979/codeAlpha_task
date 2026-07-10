"""
app.py
------
Streamlit user interface for the FAQ Chatbot.

The user can:
1. Enter a question in a text input box.
2. Click a button to get an answer.
3. See the best matching FAQ answer displayed on screen.
"""

import streamlit as st

from chatbot import FAQChatbot


@st.cache_resource
def load_chatbot():
    """
    Load and cache the FAQChatbot instance so the FAQ data is only
    loaded and vectorized once per session, not on every interaction.
    """
    return FAQChatbot(faq_path="faq_data.json")


def main():
    st.set_page_config(page_title="FAQ Chatbot", page_icon="💬")

    st.title("💬 FAQ Chatbot")
    st.write(
        "Ask a question below and I'll try to find the most relevant answer "
        "from our FAQ database using TF-IDF and Cosine Similarity."
    )

    chatbot = load_chatbot()

    # Text input for the user's question.
    user_question = st.text_input("Enter your question:", placeholder="e.g. How do I track my order?")

    # Button to trigger the answer lookup.
    if st.button("Get Answer"):
        answer, matched_question, score = chatbot.get_best_answer(user_question)

        st.subheader("Answer")
        st.write(answer)

        if matched_question:
            with st.expander("Match details"):
                st.write(f"**Matched FAQ question:** {matched_question}")
                st.write(f"**Similarity score:** {score:.2f}")

    st.divider()
    with st.expander("View all FAQ questions"):
        for item in chatbot.faq_data:
            st.markdown(f"- {item['question']}")


if __name__ == "__main__":
    main()
