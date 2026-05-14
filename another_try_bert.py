from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW  # 使用 PyTorch 的 AdamW
import torch
# def load_dataset(file_path):
#     sentences1 = []
#     sentences2 = []
#     labels = []
#     with open(file_path, 'r', encoding='utf-8') as f:
#         for line in f:
#             line = line.strip()  # 去除换行符和多余空格
#             if line:
#                 parts = line.split('\t')  # 按分隔符分割
#                 if len(parts) == 3:  # 确保每行有3部分
#                     sentences1.append(parts[0])
#                     sentences2.append(parts[1])
#                     labels.append(int(parts[2]))  # 将label转换为整数
#     return sentences1, sentences2, labels

# # 示例调用
# file_path = 'data.txt'
# sentences1, sentences2, labels = load_dataset(file_path)
# 自定义数据集类
class SentencePairDataset(Dataset):
    def __init__(self, sentences1, sentences2, labels, tokenizer, max_len):
        self.sentences1 = sentences1
        self.sentences2 = sentences2
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.sentences1)

    def __getitem__(self, idx):
        sentence1 = self.sentences1[idx]
        sentence2 = self.sentences2[idx]
        label = self.labels[idx]
        encoding = self.tokenizer.encode_plus(
            sentence1,
            sentence2,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=True,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'token_type_ids': encoding['token_type_ids'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

# 示例数据
sentences1 = [
    "4. **Apply the principle of Inclusion-Exclusion:**\n   To find the number of integers less than 101 that are multiples of either 5 or 7, we add the number of multiples of 5 and the number of multiples of 7, then subtract the number of multiples of both 5 and 7:\n   \\[\n   20 + 14 - 2 = 32\n   \\]\n\n",
    "Each pair sums to zero:\n\\[\n0 + 8 + 0 = 8\n\\]\n\n"
]
sentences2 = [
    "4. **Apply the principle of Inclusion-Exclusion:**\n   The number of integers less than 101 that are multiples of either 5 or 7 is given by:\n   \\[\n   20 + 14 - 2 = 32\n   \\]\n\n",
    "Each pair sums to zero:\n\\[\n(-8 + 8) = 0\n\\]\n\\[\n(4 + 4) = 8\n\\]\n\\[\n(-2 + 2) = 0\n\\]\n\n"
]
labels = [1, 0]  # 1 表示等价，0 表示不等价

# 指定缓存路径
cache_dir = "/data1/home/jiawei/llmmcts/merge/bert_model"

# 加载模型和tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', cache_dir=cache_dir)
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', cache_dir=cache_dir)
# 准备数据集
dataset = SentencePairDataset(sentences1, sentences2, labels, tokenizer, max_len=128)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)  # batch_size 设置为 2，因为只有两个样本

# 定义优化器（使用 PyTorch 的 AdamW）
optimizer = AdamW(model.parameters(), lr=2e-5)

# 训练模型
model.train()
for epoch in range(3):  # 假设训练3个epoch
    for batch in dataloader:
        optimizer.zero_grad()
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        token_type_ids = batch['token_type_ids']
        labels = batch['label']
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch}, Loss: {loss.item()}")

# 保存模型
model.save_pretrained('./sentence_pair_model')
tokenizer.save_pretrained('./sentence_pair_model')