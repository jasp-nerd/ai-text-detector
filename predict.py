import os

os.environ['PYTORCH_MPS_FAST_MATH'] = '1'
os.environ['PYTORCH_MPS_PREFER_METAL'] = '1'

import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import json


class TextDetectorPredictor:
    def __init__(self, model_path='./model'):
        if torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"No model at {model_path}. Run train.py first."
            )

        self.tokenizer = DistilBertTokenizer.from_pretrained(model_path)
        self.model = DistilBertForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        with open(f'{model_path}/metadata.json') as f:
            meta = json.load(f)

        self.max_len = meta.get('max_length', 512)
        self.labels = meta.get('labels', {0: 'Human', 1: 'AI-generated'})

        print(f"Model loaded from {model_path} ({self.device})")

    def predict(self, text):
        enc = self.tokenizer(
            text, truncation=True, padding=True,
            max_length=self.max_len, return_tensors='pt'
        )

        ids = enc['input_ids'].to(self.device)
        mask = enc['attention_mask'].to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids=ids, attention_mask=mask).logits
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1).item()

        human_prob = probs[0][0].item()
        ai_prob = probs[0][1].item()

        return {
            'prediction': self.labels[str(pred)],
            'confidence': probs[0][pred].item(),
            'probabilities': {
                'Human': human_prob,
                'AI-generated': ai_prob
            }
        }

    def predict_batch(self, texts):
        return [self.predict(t) for t in texts]


if __name__ == '__main__':
    predictor = TextDetectorPredictor('./model')

    samples = [
        ("Human-written", """The Renaissance was a period in European history marking the
        transition from the Middle Ages to modernity. It began in Italy in the 14th century
        and spread across Europe over the next two centuries. During this period, there was
        a revival of classical learning and wisdom, which had a profound impact on art,
        architecture, politics, literature, and science."""),

        ("AI-generated", """Artificial intelligence is revolutionizing industries worldwide.
        Machine learning algorithms can now process vast amounts of data with unprecedented
        accuracy. Deep neural networks are enabling breakthrough applications in computer
        vision, natural language processing, and autonomous systems. The future of AI holds
        immense potential for transforming society."""),
    ]

    for label, text in samples:
        result = predictor.predict(text)
        print(f"\n[{label}]")
        print(f"  prediction: {result['prediction']}")
        print(f"  confidence: {result['confidence']:.1%}")
        print(f"  human={result['probabilities']['Human']:.1%}, "
              f"ai={result['probabilities']['AI-generated']:.1%}")
