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
import copy
# 固定随机种子
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
# 初始化wandb sweep
sweep_config = {
    'method': 'bayes',  # 使用贝叶斯优化
    'metric': {
        'name': 'eval/f1',
        'goal': 'maximize'
    },
    'parameters': {
        'learning_rate': {
            'min': 1e-6,
            'max': 5e-5
        },
        'per_device_train_batch_size': {
            'values': [4]
        },
        'num_train_epochs': {
            'values': [6,10]
        },
        'weight_decay': {
            'min': 0.0,
            'max': 0.1
        },
        'em_iterations': {  # EM算法迭代次数
            'values': [3, 5]
        }
    },
    'max_trials': 1,
}
# from transformers import EarlyStoppingCallback  # 早停策略

# 下载nltk资源
nltk.download('punkt')


# 定义sweep ID
sweep_id = wandb.sweep(sweep_config, project="longformer-newem-sentence-equivalence")
# sweep_id = wandb.sweep(sweep_config, project="roberta-sentence-equivalence-sweep")

# 加载数据集
def load_data(train_path, test_path, validation_path):
    dataset = load_dataset('json', data_files={
        'train': train_path,
        'test': test_path,
        'validation': validation_path
    })
    return dataset

# 数据预处理
def preprocess_function(examples, tokenizer):
    return tokenizer(examples['Sentence1'], examples['Sentence2'], truncation='longest_first', padding='max_length', max_length=2048)

# 加载评估指标
accuracy_metric = evaluate.load("accuracy")  # 使用 evaluate 加载准确率指标

# 将段落拆分为句子
def split_paragraphs_to_sentences(examples):
    sentences1 = []
    sentences2 = []
    labels = []
    paragraph_indices = []  # 记录每个句子对应的原段落索引
    
    for idx, (para1, para2, label) in enumerate(zip(examples['Sentence1'], examples['Sentence2'], examples['labels'])):
        # 使用nltk分句
        sent_list1 = nltk.sent_tokenize(para1)
        sent_list2 = nltk.sent_tokenize(para2)

        # Filter out sentences with 3 or fewer words
        sent_list1 = [s for s in sent_list1 if len(s.split()) > 3]
        sent_list2 = [s for s in sent_list2 if len(s.split()) > 3]        
        if len(sent_list1) != len(sent_list2):
            continue
        
        # 生成所有句子对
        for ii in range(len(sent_list1)):
            sentences1.append(sent_list1[i])
            sentences2.append(sent_list2[i])
            labels.append(label)  # 初始时使用段落标签
            paragraph_indices.append(idx)
    
    return {
        'Sentence1': sentences1,
        'Sentence2': sentences2,
        'labels': labels,
        'paragraph_idx': paragraph_indices
    }

# 定义评估指标
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    probabilities = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()  # 计算正类的概率

    # 计算各项指标
    accuracy = accuracy_metric.compute(predictions=predictions, references=labels)['accuracy']
    precision = precision_score(labels, predictions, average='binary')
    recall = recall_score(labels, predictions, average='binary')
    f1 = f1_score(labels, predictions, average='binary')
    roc_auc = roc_auc_score(labels, probabilities)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }

# class CustomTrainer(Trainer):
#     def log(self, logs):
#         # 调用父类的log方法记录验证集指标
#         super().log(logs)

#         # 计算训练集指标
#         if self.state.global_step % 50 == 0:  # 每50个step记录一次训练集指标
#             train_pred = self.predict(self.train_dataset)
#             train_metrics = compute_metrics((train_pred.predictions, train_pred.label_ids))
#             train_metrics = {f"train/{k}": v for k, v in train_metrics.items()}  # 添加前缀
#             train_metrics["train/loss"] = train_pred.metrics['eval_loss']  # 记录训练集loss
#             self.log(train_metrics)  # 记录训练集指标到wandb
#         if self.state.global_step % 50 == 0:  # 每50个step记录一次训练集指标
#             eval_pred = self.predict(self.eval_dataset)
#             eval_metrics = compute_metrics((eval_pred.predictions, eval_pred.label_ids))
#             eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}  # 添加前缀
#             eval_metrics["eval/loss"] = eval_pred.metrics['eval_loss']  # 记录训练集loss
#             self.log(eval_metrics)  # 记录训练集指标到wandb

# 定义扩展的Trainer来处理加权损失
# class WeightedCustomTrainer(Trainer):
#     def compute_loss(self, model, inputs, return_outputs=False):
#         labels = inputs.pop("labels")
#         weights = inputs.pop("weights", None)
#         outputs = model(**inputs)
#         logits = outputs.get("logits")
        
#         # 计算加权损失
#         loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
#         loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        
#         # 应用样本权重
#         if weights is not None:
#             weights = weights.float()
#             loss = loss * weights
        
#         loss = loss.mean()
        
#         return (loss, outputs) if return_outputs else loss
    
# EM算法训练函数
def em_train():
    # 初始化wandb
    wandb.init()

    # 加载预训练模型和分词器
    model_name = 'results/longformer_results/checkpoint-24265'
    # model_name = 'allenai/longformer-base-4096'
    tokenizer = LongformerTokenizer.from_pretrained(model_name)
    model = LongformerForSequenceClassification.from_pretrained(model_name)

    # 加载数据集
    train_path = 'data/traindata_with_result_10.json'  # 替换为你的训练集路径
    test_path = 'data/testdata_with_result.json'    # 替换为你的测试集路径
    validation_path = 'data/validationdata_with_result.json'  # 替换为你的验证集路径
    dataset = load_data(train_path, test_path, validation_path)

    # 对训练集应用EM算法
    train_dataset = dataset['train'].shuffle(seed=seed)
    # train_dataset = dataset['train']
    
    # 将段落拆分为句子对
    sentences_dataset = split_paragraphs_to_sentences(train_dataset)
    
    # 创建句子级数据集
    from datasets import Dataset
    sentence_dataset = Dataset.from_dict(sentences_dataset)
    
    # 对句子数据集进行编码
    encoded_sentence_dataset = sentence_dataset.map(
        lambda x: preprocess_function(x, tokenizer), 
        batched=True
    )
    
    # 预处理验证集和测试集
    encoded_validation = dataset['validation'].map(
        lambda x: preprocess_function(x, tokenizer), 
        batched=True
    )
    
    encoded_test = dataset['test'].map(
        lambda x: preprocess_function(x, tokenizer), 
        batched=True
    )
    
    # EM迭代
    em_iterations = wandb.config.em_iterations
    
    # 首先使用初始标签进行训练（初始化阶段）
    training_args = TrainingArguments(
        output_dir=f'./results/longformer_em_init',
        eval_strategy="epoch",
        learning_rate=wandb.config.learning_rate,
        per_device_train_batch_size=10,
        per_device_eval_batch_size=10,
        num_train_epochs=wandb.config.num_train_epochs/em_iterations,
        weight_decay=wandb.config.weight_decay,
        logging_dir='./logs',
        logging_steps=10,
        report_to="wandb",
        save_strategy="epoch",
        load_best_model_at_end=False,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2
    )
    
    # 定义Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded_sentence_dataset,
        eval_dataset=encoded_validation,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )
    
    # # 训练初始模型
    # trainer.train()
    label_1_percentage = np.mean(sentence_dataset["labels"])
    wandb.log({f"em_iter_-1_weighted_label_mean": label_1_percentage})    
    for em_iter in range(em_iterations):
        print(f"EM算法迭代 {em_iter+1}/{em_iterations}")
        
        # E步骤：预测句子对的概率
        predictions = trainer.predict(encoded_sentence_dataset)
        probs = torch.softmax(torch.tensor(predictions.predictions), dim=-1)[:, 1].numpy()
        
        # 计算每个句子对为负的概率
        neg_probs = 1 - probs
        
        # 创建加权标签
        paragraph_indices = sentence_dataset['paragraph_idx']
        # paragraph_indices = sentences_dataset['paragraph_idx']
        unique_indices = np.unique(paragraph_indices)
        
        # 初始化加权标签
        weighted_labels = np.zeros(len(encoded_sentence_dataset))
        
        for paragraph_idx in tqdm(unique_indices, desc="更新句子标签"):
            para_idx = int(paragraph_idx)
            # 获取当前段落的所有句子对索引
            sent_indices = [i for i, p_idx in enumerate(paragraph_indices) if p_idx == paragraph_idx]
            
            # 获取段落真实标签
            true_label = train_dataset[para_idx]['labels']
            # true_label = train_dataset[paragraph_idx]['labels']
            
            if true_label == 1:  # 如果段落是等价的
                # 所有子句标签设为1
                for idx in sent_indices:
                    weighted_labels[idx] = 1.0
            else:  # 如果段落不等价 (true_label == 0)
                # 计算每个子句的负责任(responsibility)
                # 负责任公式: p(z_i=0|y=0,x) = p(z_i=0|x_i) / [1 - ∏_j p(z_j=1|x_j)]
                
                # 首先计算分母: 1 - ∏_j p(z_j=1|x_j)
                prob_all_positive = np.prod([probs[idx] for idx in sent_indices])
                denominator = 1 - prob_all_positive
                
                # 避免分母为0，添加一个小的epsilon值
                if denominator < 1e-10:
                    denominator = 1e-10
                
                # 计算每个子句的负责任
                for idx in sent_indices:
                    neg_responsibility = neg_probs[idx] / denominator
                    # E[z_i] = 1 - p(z_i=0|y=0,x)
                    weighted_labels[idx] = 1 - neg_responsibility
                    
                    # 确保权重在合理范围内
                    weighted_labels[idx] = max(0.0, min(1.0, weighted_labels[idx]))
        
        # 记录本次迭代的标签分布
        label_1_percentage = np.mean(weighted_labels)
        wandb.log({f"em_iter_{em_iter}_weighted_label_mean": label_1_percentage})
        
        # 使用加权标签创建新的训练集
        # 由于Trainer不直接支持样本权重，我们需要扩展CustomTrainer来实现加权损失
        # 我们这里存储加权标签，并在自定义Trainer中使用
        
        # 创建新的数据集，包含原始特征和加权标签
        weighted_dataset = encoded_sentence_dataset.remove_columns(['labels'])
        weighted_dataset = weighted_dataset.add_column('labels', weighted_labels)
        # weighted_dataset = weighted_dataset.add_column('labels', encoded_sentence_dataset['labels'])
        # weighted_dataset = weighted_dataset.add_column('weights', weighted_labels)
        
        # 训练参数
        training_args = TrainingArguments(
            output_dir=f'./results/longformer_em_iter{em_iter}',
            eval_strategy="epoch",
            learning_rate=wandb.config.learning_rate,
            per_device_train_batch_size=wandb.config.per_device_train_batch_size,
            per_device_eval_batch_size=wandb.config.per_device_train_batch_size,
            num_train_epochs=wandb.config.num_train_epochs/em_iterations,
            weight_decay=wandb.config.weight_decay,
            logging_dir='./logs',
            logging_steps=10,
            report_to="wandb",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=2
        )
        
        # 定义Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=weighted_dataset,
            eval_dataset=encoded_validation,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics
        )
        
        # 训练模型
        trainer.train()
    
    # 最终评估
    final_eval_results = trainer.evaluate(encoded_validation)
    print("Validation Results:", final_eval_results)
    
    test_results = trainer.evaluate(encoded_test)
    print("Test Results:", test_results)
    
    # 将测试集结果记录到wandb
    wandb.log({
        "test/accuracy": test_results['eval_accuracy'],
        "test/precision": test_results['eval_precision'],
        "test/recall": test_results['eval_recall'],
        "test/f1": test_results['eval_f1'],
        "test/roc_auc": test_results['eval_roc_auc'],
        "test/loss": test_results['eval_loss'],
    })
    
    # 保存最终模型
    trainer.save_model('./final_em_model')

# 启动sweep
wandb.agent(sweep_id, function=em_train)