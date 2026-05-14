import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from transformers.models.longformer import LongformerTokenizer, LongformerForSequenceClassification
from datasets import load_dataset
import evaluate  # 使用 evaluate 库代替 load_metric
import wandb
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import random
import nltk
from tqdm import tqdm
from Levenshtein import distance
from sentence_transformers import SentenceTransformer, util
# from transformers import LongformerTokenizer, LongformerModel
from transformers import LongformerTokenizer, LongformerForSequenceClassification
import torch
import torch.nn.functional as F

nltk.download('punkt')
MODEL = LongformerForSequenceClassification.from_pretrained("/data1/home/jiawei/llmmcts/merge/results/longformer_results/checkpoint-24265")
TOKENIZER = LongformerTokenizer.from_pretrained("/data1/home/jiawei/llmmcts/merge/results/longformer_results/checkpoint-24265")
def preprocess_function(Sentence1, Sentence2, tokenizer):
    return tokenizer(Sentence1, Sentence2, truncation='longest_first', padding='max_length', max_length=2048, return_tensors="pt")

def split_paragraphs_to_sentences(para1, para2):
    sentences1 = []
    sentences2 = []
    labels = []
    paragraph_indices = []  # 记录每个句子对应的原段落索引

    sent_list1 = nltk.sent_tokenize(para1)
    sent_list2 = nltk.sent_tokenize(para2)

    # Filter out sentences with 3 or fewer words
    sent_list1 = [s for s in sent_list1 if len(s.split()) > 3]
    sent_list2 = [s for s in sent_list2 if len(s.split()) > 3]
    if len(sent_list1) != len(sent_list2):
        return None
    else:
        for i in range(len(sent_list1)):
            sentences1.append(sent_list1[i])
            sentences2.append(sent_list2[i])
    
    # # 生成所有句子对
    # for s1 in sent_list1:
    #     for s2 in sent_list2:
    #         if len(s1.split()) > 3 and len(s2.split()) > 3:  # 只保留长度超过3个词的句子对
    #             sentences1.append(s1)
    #             sentences2.append(s2)

    print(sentences1)
    print(sentences2)

    return {
        'Sentence1': sentences1,
        'Sentence2': sentences2,
    }

def is_similar_str_pair(str1: str, str2: str, metric="levenshtein_ratio", threshold=0.95) -> bool:
    ratio = 1 - distance(str1, str2) / max(len(str1), len(str2))
    if ratio <= 0.75:
        return False
    if metric == "levenshtein_ratio":
        # ratio = 1 - distance(str1, str2) / max(len(str1), len(str2))
        return ratio > threshold
    elif metric == "model_merge":
        inputs = preprocess_function(str1, str2, TOKENIZER)
        with torch.no_grad():
            outputs = MODEL(**inputs)
            logits = outputs.logits 
            probabilities = torch.softmax(logits, dim=-1)
        predicted_label = torch.argmax(probabilities, dim=1).item()        
        return True if predicted_label else False
    else:
        raise NotImplementedError("未实现的merge method")
    return False

if __name__ == '__main__':
    # model = LongformerForSequenceClassification.from_pretrained("/data1/home/jiawei/llmmcts/merge/results/longformer_results/checkpoint-24265")
    # tokenizer = LongformerTokenizer.from_pretrained("/data1/home/jiawei/llmmcts/merge/results/longformer_results/checkpoint-24265")

    sentence1 = "Therefore a = -1. And the b is 0. The result is a+b=1."
    sentence2 = "Therefore a = 1. And the b is 0. The result is a+b=1."

    sentences_pairs = split_paragraphs_to_sentences(sentence1, sentence2)
    for st1, st2 in zip(sentences_pairs['Sentence1'], sentences_pairs['Sentence2']):
        inputs = preprocess_function(st1, st2, TOKENIZER)
        with torch.no_grad():
            outputs = MODEL(**inputs)
            logits = outputs.logits 
            probabilities = torch.softmax(logits, dim=-1)
        predicted_label = torch.argmax(probabilities, dim=1).item()
        similarity_score = probabilities[0][1].item()
        print(predicted_label, similarity_score)
        print(logits)