import json
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification, AdamW, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import random

# 超参数
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 2e-5
# !!!TBD
MAX_LENGTH = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载数据集
def load_data(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

# # 数据增强：随机交换句子对
# def augment_data(sentence1, sentence2, label):
#     if random.random() > 0.5:
#         return sentence2, sentence1, label
#     return sentence1, sentence2, label

# 自定义数据集类
class SentenceSimilarityDataset(Dataset):
    def __init__(self, data, tokenizer, max_length, augment=False):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        sentence1 = item['sentence1']
        sentence2 = item['sentence2']
        label = item['label']

        # if self.augment:
        #     sentence1, sentence2, label = augment_data(sentence1, sentence2, label)

        inputs = self.tokenizer(
            sentence1, sentence2,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': inputs['input_ids'].squeeze(0),
            'attention_mask': inputs['attention_mask'].squeeze(0),
            'token_type_ids': inputs['token_type_ids'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.float)
        }

# 加载数据和分词器
data = load_data('train_set.json')
train_data, val_data = train_test_split(data, test_size=0.2, random_state=42)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')  # 替换为 math-bert 的分词器路径

# 创建数据集和数据加载器
train_dataset = SentenceSimilarityDataset(train_data, tokenizer, MAX_LENGTH, augment=True)
val_dataset = SentenceSimilarityDataset(val_data, tokenizer, MAX_LENGTH)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 加载预训练模型
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=1)  # 替换为 math-bert 的模型路径
model.to(DEVICE)

# 定义优化器和学习率调度器
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

# 训练函数
def train(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        token_type_ids = batch['token_type_ids'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
    return total_loss / len(dataloader)

# 评估函数
def evaluate(model, dataloader, device):
    model.eval()
    predictions, true_labels = [], []
    total_loss = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, labels=labels)
            loss = outputs.loss
            logits = outputs.logits

            total_loss += loss.item()
            predictions.extend(torch.sigmoid(logits).cpu().numpy())
            true_labels.extend(labels.cpu().numpy())

    predictions = np.array(predictions) > 0.5
    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions)
    return total_loss / len(dataloader), accuracy, f1

# 训练和评估
from itertools import product

# 定义超参数搜索空间
BATCH_SIZES = [8, 16, 32]
EPOCHS_LIST = [3, 5, 10]
LEARNING_RATES = [1e-5, 2e-5, 5e-5]

# 网格搜索
best_f1 = 0
best_params = {}

for batch_size, epochs, learning_rate in product(BATCH_SIZES, EPOCHS_LIST, LEARNING_RATES):
    print(f"\nTraining with BATCH_SIZE={batch_size}, EPOCHS={epochs}, LEARNING_RATE={learning_rate}")

    # # 创建数据集和数据加载器
    # train_dataset = SentenceSimilarityDataset(train_data, tokenizer, MAX_LENGTH, augment=True)
    # val_dataset = SentenceSimilarityDataset(val_data, tokenizer, MAX_LENGTH)
    # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    # val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # # 加载预训练模型
    # model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=1)  # 替换为 math-bert 的模型路径
    # model.to(DEVICE)

    # # 定义优化器和学习率调度器
    # optimizer = AdamW(model.parameters(), lr=learning_rate)
    # total_steps = len(train_loader) * epochs
    # scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    # 训练和评估
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        train_loss = train(model, train_loader, optimizer, scheduler, DEVICE)
        val_loss, val_accuracy, val_f1 = evaluate(model, val_loader, DEVICE)
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, Val F1: {val_f1:.4f}")

    # 保存最佳模型
    if val_f1 > best_f1:
        best_f1 = val_f1
        best_params = {
            'batch_size': batch_size,
            'epochs': epochs,
            'learning_rate': learning_rate
        }
        torch.save(model.state_dict(), 'best_model.pth')
        print("Best model saved!")

# 输出最佳超参数
print(f"\nBest F1 Score: {best_f1:.4f}")
print(f"Best Hyperparameters: {best_params}")

# 加载最佳模型
model.load_state_dict(torch.load('best_model.pth'))

# 测试推理
def predict_similarity(sentence1, sentence2, model, tokenizer, device):
    model.eval()
    inputs = tokenizer(sentence1, sentence2, max_length=MAX_LENGTH, padding='max_length', truncation=True, return_tensors='pt')
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    token_type_ids = inputs['token_type_ids'].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        logits = outputs.logits
        similarity_score = torch.sigmoid(logits).item()
    return similarity_score

# 示例推理
sentence1 = "What is the derivative of x^2?"
sentence2 = "How do you differentiate x squared?"
score = predict_similarity(sentence1, sentence2, model, tokenizer, DEVICE)
print(f"Similarity Score: {score:.4f}")