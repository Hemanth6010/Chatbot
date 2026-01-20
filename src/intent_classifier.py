import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
from sklearn.linear_model import LogisticRegression


class IntentClassifier:
    def __init__(self, csv_path, max_samples=3000):
        # Load BERT
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.bert.eval()

        # Load dataset
        data = pd.read_csv(csv_path)

        # Limit samples for speed
        self.texts = data["clean_text"].astype(str).tolist()[:max_samples]
        self.labels = data["intent"].astype(str).tolist()[:max_samples]

        # Encode labels
        self.label_map = {label: i for i, label in enumerate(set(self.labels))}
        self.inverse_label_map = {v: k for k, v in self.label_map.items()}
        y = [self.label_map[label] for label in self.labels]

        # Create embeddings
        X = self._embed_texts(self.texts)

        # Train classifier
        self.classifier = LogisticRegression(max_iter=1000)
        self.classifier.fit(X, y)

    def _embed_texts(self, texts):
        embeddings = []

        with torch.no_grad():
            for text in texts:
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=64
                )
                outputs = self.bert(**inputs)

                # Mean pooling
                emb = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
                embeddings.append(emb)

        return embeddings

    def predict_intent(self, text):
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=64
        )

        with torch.no_grad():
            outputs = self.bert(**inputs)
            emb = outputs.last_hidden_state.mean(dim=1).numpy()

        pred = self.classifier.predict(emb)[0]
        return self.inverse_label_map[pred]
