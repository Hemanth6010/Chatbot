import json
import torch
from sklearn.metrics.pairwise import cosine_similarity
from src.embedder import BertEmbedder

class Chatbot:
    def __init__(self, data_path):
        self.embedder = BertEmbedder()

        with open(data_path, "r") as f:
            self.qa_data = json.load(f)

        self.questions = [item["question"] for item in self.qa_data]
        self.answers = [item["answer"] for item in self.qa_data]

        self.question_embeddings = torch.vstack(
            [self.embedder.get_embedding(q) for q in self.questions]
        )

    def get_response(self, user_input):
        user_embedding = self.embedder.get_embedding(user_input)

        similarities = cosine_similarity(
            user_embedding.numpy(),
            self.question_embeddings.numpy()
        )

        best_match_idx = similarities.argmax()
        confidence = similarities[0][best_match_idx]

        if confidence < 0.7:
            return "Sorry, I didn't understand that."

        return self.answers[best_match_idx]
