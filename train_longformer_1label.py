import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from transformers.models.longformer import LongformerTokenizer, LongformerForSequenceClassification
from datasets import load_dataset, Value
import evaluate  # 使用 evaluate 库代替 load_metric
import wandb
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import random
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
            'values': [3, 5]
        },
        'weight_decay': {
            'min': 0.0,
            'max': 0.1
        }
    },
    'max_trials': 5,
}
# from transformers import EarlyStoppingCallback  # 早停策略


# 初始化wandb sweep
# sweep_config = {
#     'method': 'grid',  # 使用网格搜索
#     'metric': {
#         'name': 'eval/f1',
#         'goal': 'maximize'
#     },
#     'parameters': {
#         'learning_rate': {
#             'values': [5e-6, 1e-5, 5e-5]  # 网格搜索的学习率
#         },
#         'per_device_train_batch_size': {
#             'values': [4]  # 网格搜索的批量大小
#         },
#         'num_train_epochs': {
#             'values': [6]  # 网格搜索的训练轮数
#         },
#         'weight_decay': {
#             'values': [0.0, 0.01, 0.1]  # 网格搜索的权重衰减
#         }
#     },
#     # 'early_terminate': {  # 早停策略
#     #     'type': 'hyperband',
#     #     'min_iter': 2,
#     #     'eta': 2
#     # }
# }
# 定义sweep ID
sweep_id = wandb.sweep(sweep_config, project="longformer-1label-sentence-equivalence-sweep")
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

# 定义评估指标
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = (logits > 0.5).astype(int)  # 将输出值大于0.5的视为正类
    probabilities = torch.sigmoid(torch.tensor(logits)).numpy()  # 计算正类的概率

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
#         if self.state.global_step % 5 == 0:  # 每50个step记录一次训练集指标
#             train_pred = self.predict(self.train_dataset)
#             train_metrics = compute_metrics((train_pred.predictions, train_pred.label_ids))
#             train_metrics = {f"train/{k}": v for k, v in train_metrics.items()}  # 添加前缀
#             self.log(train_metrics)  # 记录训练集指标到wandb
#         if self.state.global_step % 5 == 0:  # 每50个step记录一次训练集指标
#             eval_pred = self.predict(self.eval_dataset)
#             eval_metrics = compute_metrics((eval_pred.predictions, eval_pred.label_ids))
#             eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}  # 添加前缀
#             self.log(eval_metrics)  # 记录训练集指标到wandb
# 训练函数
def train():
    # 初始化wandb
    wandb.init()

    # 加载预训练模型和分词器
    model_name = 'allenai/longformer-base-4096'
    tokenizer = LongformerTokenizer.from_pretrained(model_name)
    model = LongformerForSequenceClassification.from_pretrained(model_name, num_labels=1)
    # model_name = 'roberta-base'
    # tokenizer = RobertaTokenizer.from_pretrained(model_name, model_max_length=512)
    # model = RobertaForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # 加载数据集
    train_path = 'data/traindata_with_result.json'  # 替换为你的训练集路径
    # test_path = 'data/traindata_with_result_10.json'    # 替换为你的测试集路径
    # validation_path = 'data/traindata_with_result_10.json'  # 替换为你的验证集路径
    test_path = 'data/testdata_with_result.json'    # 替换为你的测试集路径
    validation_path = 'data/validationdata_with_result.json'  # 替换为你的验证集路径
    dataset = load_data(train_path, test_path, validation_path)

    # 预处理数据集
    encoded_dataset = dataset.map(lambda x: preprocess_function(x, tokenizer), batched=True)
    # 打乱训练集
    train_dataset = encoded_dataset['train'].shuffle(seed=seed)  # 打乱训练集，随机种子为 42
    train_dataset = train_dataset.cast_column("labels", Value("float32"))
    # 定义训练参数
    training_args = TrainingArguments(
        output_dir='./results/longformer_1label_results',
        eval_strategy="epoch",
        learning_rate=wandb.config.learning_rate,
        per_device_train_batch_size=wandb.config.per_device_train_batch_size,
        per_device_eval_batch_size=16,
        num_train_epochs=wandb.config.num_train_epochs,
        weight_decay=wandb.config.weight_decay,
        logging_dir='./logs',
        logging_steps=500,
        report_to="wandb",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=3
    )

    # 定义Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=encoded_dataset['validation'],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
        # callbacks=[EarlyStoppingCallback(early_stopping_patience=30)]

    # 训练模型
    trainer.train()

    # 验证模型（在验证集上）
    eval_results_validation = trainer.evaluate(encoded_dataset['validation'])
    print("Validation Results:", eval_results_validation)

    # 测试模型（在测试集上）
    eval_results_test = trainer.evaluate(encoded_dataset['test'])
    print("Test Results:", eval_results_test)

    # 将测试集结果记录到wandb
    wandb.log({
        "test/accuracy": eval_results_test['eval_accuracy'],
        "test/precision": eval_results_test['eval_precision'],
        "test/recall": eval_results_test['eval_recall'],
        "test/f1": eval_results_test['eval_f1'],
        "test/roc_auc": eval_results_test['eval_roc_auc'],
        "test/loss": eval_results_test['eval_loss'],
    })

    # 保存模型
    trainer.save_model('./final_1label_model')

# 启动sweep
wandb.agent(sweep_id, function=train)