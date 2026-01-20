from src.chatbot import Chatbot

chatbot = Chatbot("data/processed/qa_pairs.json")

print("BERT NLP Chatbot (type 'exit' to quit)")

while True:
    user_input = input("You: ").strip().lower()

    if user_input in ["exit", "quit", "bye"]:
        print("Bot: goodbye! Have a great day.")
        break

    response = chatbot.get_response(user_input)
    print("Bot:", response)
