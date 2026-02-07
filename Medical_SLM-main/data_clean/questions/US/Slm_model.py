import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration
from torch.optim import AdamW
from tqdm import tqdm
import os

# Configurations
MODEL_NAME = 't5-base'
TRAIN_PATH = os.path.join(os.path.dirname(__file__), 'train.jsonl')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 't5_medqa_trained')
BATCH_SIZE = 4
EPOCHS = 3
MAX_INPUT_LENGTH = 512
MAX_OUTPUT_LENGTH = 64
LEARNING_RATE = 3e-5
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Custom Dataset
class QADataset(Dataset):
    def __init__(self, data, tokenizer, max_input_length, max_output_length):
        self.data = data
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        question = item['question']
        answer = item['answer']
        input_enc = self.tokenizer(
            question,
            truncation=True,
            padding='max_length',
            max_length=self.max_input_length,
            return_tensors='pt',
        )
        target_enc = self.tokenizer(
            answer,
            truncation=True,
            padding='max_length',
            max_length=self.max_output_length,
            return_tensors='pt',
        )
        return {
            'input_ids': input_enc['input_ids'].squeeze(),
            'attention_mask': input_enc['attention_mask'].squeeze(),
            'labels': target_enc['input_ids'].squeeze(),
        }

# Load data
def load_jsonl(path, max_records=None):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_records is not None and i >= max_records:
                break
            data.append(json.loads(line))
    return data

def main():
    print('Loading data...')
    data = load_jsonl(TRAIN_PATH, max_records=100)
    print(f'Total samples: {len(data)}')

    print('Loading tokenizer and model...')
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.to(DEVICE)

    dataset = QADataset(data, tokenizer, MAX_INPUT_LENGTH, MAX_OUTPUT_LENGTH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    print('Starting training...')
    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for batch in tqdm(dataloader, desc=f'Epoch {epoch+1}/{EPOCHS}'):
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            labels[labels == tokenizer.pad_token_id] = -100  # Ignore padding in loss

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            epoch_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f'Epoch {epoch+1} loss: {epoch_loss/len(dataloader):.4f}')

    print(f'Saving model to {OUTPUT_DIR}...')
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print('Training complete!')

if __name__ == '__main__':
    main()