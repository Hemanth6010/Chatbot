import json
import streamlit as st
from src.intent_classifier import IntentClassifier

st.set_page_config(page_title="NLP Friend Chatbot", page_icon="🤖")

st.title("🤖 Friendly NLP Chatbot")
st.caption("BERT-powered | Feels human ")

@st.cache_resource
def load_model():
    return IntentClassifier("data/labeled_twitter_support.csv")

classifier = load_model()

with open("data/processed/intent_responses.json") as f:
    responses = json.load(f)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for role, message in st.session_state.messages:
    with st.chat_message(role):
        st.markdown(message)

# Chat input (THIS IS THE KEY FIX)
user_input = st.chat_input("Talk to me...")

if user_input:
    # Save user message
    st.session_state.messages.append(("user", user_input))

    text = user_input.lower()

    # 🟢 FRIEND / CASUAL CHAT LAYER
    if any(word in text for word in ["hi", "hello", "hey"]):
        reply = "Hey 👋 I’m here. How was your day?"

    elif "how are you" in text:
        reply = "I’m doing good 😊 Thanks for asking. What’s on your mind?"

    elif any(word in text for word in ["sad", "lonely", "depressed", "upset", "down"]):
        reply = "That sounds tough 😔 I’m here for you. Want to talk about it?"

    elif any(word in text for word in ["happy", "excited", "great", "good"]):
        reply = "That’s awesome 😄 Tell me more!"

    elif any(word in text for word in ["stress", "tired", "pressure"]):
        reply = "That sounds exhausting 😮‍💨 Take it easy. Want to vent?"

    elif any(word in text for word in ["thank", "thanks"]):
        reply = "Anytime 😊 I’ve got your back."

    # 🟡 ML INTENT CLASSIFICATION LAYER
    else:
        intent = classifier.predict_intent(user_input)
        reply = responses.get(intent, "Hmm 🤔 I’m listening… tell me more.")

    # Save bot message
    st.session_state.messages.append(("assistant", reply))

    # Rerun to show immediately
    st.rerun()
