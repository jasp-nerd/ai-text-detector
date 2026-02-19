import os

# need to set these before torch import for MPS to work properly
os.environ['PYTORCH_MPS_FAST_MATH'] = '1'
os.environ['PYTORCH_MPS_PREFER_METAL'] = '1'

import torch
from torch.utils.data import DataLoader
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm
import pandas as pd
import numpy as np
import json


class AITextDetector:
    def __init__(self, model_name='distilbert-base-uncased', max_len=256):
        self.model_name = model_name
        self.max_len = max_len

        if torch.backends.mps.is_available():
            self.device = torch.device('mps')
            print(f"Using Apple Silicon GPU (MPS)")
        else:
            self.device = torch.device('cpu')
            print(f"Using CPU")

        self.use_amp = (self.device.type == 'mps')

        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        ).to(self.device)

    def prepare_data(self, max_samples=30000, val_split=0.15):
        """Loads GPT-wiki-intro dataset and splits into train/val."""
        print("Loading dataset...")
        ds = load_dataset('aadityaubhat/GPT-wiki-intro')

        texts = []
        labels = []
        n = min(len(ds['train']), max_samples // 2)

        for item in list(ds['train'])[:n]:
            texts.append(item['wiki_intro'])
            labels.append(0)  # human
            texts.append(item['generated_intro'])
            labels.append(1)  # ai

        # shuffle
        idx = np.random.permutation(len(texts))
        texts = [texts[i] for i in idx]
        labels = [labels[i] for i in idx]

        split = int(len(texts) * val_split)
        train_texts, val_texts = texts[split:], texts[:split]
        train_labels, val_labels = labels[split:], labels[:split]

        print(f"  train: {len(train_texts)}, val: {len(val_texts)}")
        print(f"  human: {labels.count(0)}, ai: {labels.count(1)}")

        return train_texts, train_labels, val_texts, val_labels

    def tokenize(self, texts, labels):
        enc = self.tokenizer(
            texts, truncation=True, padding=True,
            max_length=self.max_len, return_tensors='pt'
        )
        return torch.utils.data.TensorDataset(
            enc['input_ids'], enc['attention_mask'], torch.tensor(labels)
        )

    def train(self, epochs=3, batch_size=16, lr=2e-5, save_dir='./model'):
        print(f"\n--- Training config ---")
        print(f"  epochs={epochs}, batch_size={batch_size}, lr={lr}")
        print(f"  device={self.device}, amp={self.use_amp}")
        print()

        train_texts, train_labels, val_texts, val_labels = self.prepare_data()

        train_ds = self.tokenize(train_texts, train_labels)
        val_ds = self.tokenize(val_texts, val_labels)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=0, pin_memory=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size,
                                num_workers=0, pin_memory=False)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * 0.1),
            num_training_steps=total_steps
        )

        scaler = torch.amp.GradScaler('mps') if self.use_amp else None

        best_acc = 0
        stats = []

        for epoch in range(epochs):
            print(f"Epoch {epoch+1}/{epochs}")

            # --- train ---
            self.model.train()
            running_loss = 0
            all_preds, all_labels = [], []

            for batch in tqdm(train_loader, desc='  train'):
                ids, mask, labs = [b.to(self.device) for b in batch]
                optimizer.zero_grad(set_to_none=True)

                if self.use_amp:
                    with torch.amp.autocast('mps', dtype=torch.float16):
                        out = self.model(input_ids=ids, attention_mask=mask, labels=labs)
                    running_loss += out.loss.item()
                    scaler.scale(out.loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    out = self.model(input_ids=ids, attention_mask=mask, labels=labs)
                    running_loss += out.loss.item()
                    out.loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()

                scheduler.step()
                all_preds.extend(torch.argmax(out.logits, dim=1).cpu().numpy())
                all_labels.extend(labs.cpu().numpy())

            train_loss = running_loss / len(train_loader)
            train_acc = accuracy_score(all_labels, all_preds)

            if self.device.type == 'mps':
                torch.mps.empty_cache()

            # --- validate ---
            self.model.eval()
            running_loss = 0
            all_preds, all_labels = [], []

            with torch.no_grad():
                for batch in tqdm(val_loader, desc='  val'):
                    ids, mask, labs = [b.to(self.device) for b in batch]
                    if self.use_amp:
                        with torch.amp.autocast('mps', dtype=torch.float16):
                            out = self.model(input_ids=ids, attention_mask=mask, labels=labs)
                    else:
                        out = self.model(input_ids=ids, attention_mask=mask, labels=labs)

                    running_loss += out.loss.item()
                    all_preds.extend(torch.argmax(out.logits, dim=1).cpu().numpy())
                    all_labels.extend(labs.cpu().numpy())

            val_loss = running_loss / len(val_loader)
            val_acc = accuracy_score(all_labels, all_preds)
            prec, rec, f1, _ = precision_recall_fscore_support(
                all_labels, all_preds, average='binary'
            )

            cm = confusion_matrix(all_labels, all_preds)
            print(f"  train_loss={train_loss:.4f}  train_acc={train_acc:.4f}")
            print(f"  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")
            print(f"  precision={prec:.4f}  recall={rec:.4f}  f1={f1:.4f}")
            print(f"  confusion matrix: {cm.tolist()}")

            stats.append({
                'epoch': epoch + 1,
                'train_loss': train_loss, 'train_acc': train_acc,
                'val_loss': val_loss, 'val_acc': val_acc,
                'precision': prec, 'recall': rec, 'f1': f1
            })

            if val_acc > best_acc:
                best_acc = val_acc
                print(f"  -> new best model (val_acc={val_acc:.4f}), saving...")
                self._save(save_dir)

            if self.device.type == 'mps':
                torch.mps.empty_cache()

        pd.DataFrame(stats).to_csv(f'{save_dir}/training_stats.csv', index=False)
        print(f"\nDone! Best val accuracy: {best_acc:.4f}")
        print(f"Model saved to {save_dir}/")

        return stats

    def _save(self, path):
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

        meta = {
            'model_name': self.model_name,
            'max_length': self.max_len,
            'labels': {0: 'Human', 1: 'AI-generated'}
        }
        with open(f'{path}/metadata.json', 'w') as f:
            json.dump(meta, f, indent=2)


if __name__ == '__main__':
    detector = AITextDetector()

    detector.train(
        epochs=3,
        batch_size=32,
        lr=2e-5,
        save_dir='./model'
    )
