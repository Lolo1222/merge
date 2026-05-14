import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from datasets import load_dataset
import evaluate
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
            'values': [8]  # 可以尝试更小的 batch size，因为Qwen2.5-0.5B是相对较小的模型
        },
        'num_train_epochs': {
            'values': [2, 3] # 贝叶斯优化可以尝试更多的 epoch
        },
        'weight_decay': {
            'min': 0.0,
            'max': 0.1
        },
        'gradient_accumulation_steps': { # 模拟更大的 batch size，如果显存有限可以尝试
            'values': [1]
        },
        'lr_scheduler_type': { # 尝试不同的学习率调度器
            'values': ["cosine"]
        },
        'warmup_ratio': { # 相对于总训练步数的预热比例
            'values': [0.0]
        }
    },
    'max_trials': 8, # 设置尝试的最大实验次数
}
sweep_id = wandb.sweep(sweep_config, project="qwen2.5-sentence-equivalence-sweep-direct-label")

# 加载数据集
def load_data(train_path, test_path, validation_path):
    dataset = load_dataset('json', data_files={
        'train': train_path,
        'test': test_path,
        'validation': validation_path
    })
    return dataset

# 数据预处理
# def preprocess_function(examples, tokenizer):
#     sentences1 = examples['Sentence1']
#     sentences2 = examples['Sentence2']
#     labels = examples['labels']
#     prompts = [
#         f"Determine if the following two sentences are semantically equivalent. Output only '0' (not equivalent) or '1' (equivalent).\nSentence 1: {s1}\nSentence 2: {s2}\nOutput:"
#         for s1, s2 in zip(sentences1, sentences2)
#     ]

#     model_inputs = tokenizer(prompts, truncation=True, padding=True, return_tensors='pt')
#     # model_inputs = tokenizer(prompts, truncation=True, padding='longest', return_tensors='pt')
#     label_texts = [str(label) for label in labels]
#     label_inputs = tokenizer(label_texts, add_special_tokens=False, return_tensors='pt')

#     input_ids = []
#     attention_mask = []
#     new_labels = []

#     max_len = max(len(ids) for ids in model_inputs['input_ids']) # 获取当前批次中最长的输入序列长度

#     for i in range(len(prompts)):
#         prompt_input_ids = model_inputs['input_ids'][i]
#         prompt_attention_mask = model_inputs['attention_mask'][i]
#         label_input_ids = label_inputs['input_ids'][i]

#         combined_input_ids = torch.cat([prompt_input_ids, label_input_ids], dim=0)
#         combined_attention_mask = torch.cat([prompt_attention_mask, torch.ones_like(label_input_ids)], dim=0)

#         input_ids.append(combined_input_ids)
#         attention_mask.append(combined_attention_mask)

#         label_tensor = torch.cat([torch.full_like(prompt_input_ids, -100), label_input_ids], dim=0)

#         # 对 labels 进行 padding，使其长度与 input_ids 相同
#         padding_length = max_len - len(label_tensor)
#         if padding_length > 0:
#             label_tensor = torch.cat([label_tensor, torch.full((padding_length,), -100)], dim=0)

#         new_labels.append(label_tensor)

#     model_inputs['input_ids'] = torch.stack(input_ids)
#     model_inputs['attention_mask'] = torch.stack(attention_mask)
#     model_inputs['labels'] = torch.stack(new_labels)

#     return model_inputs

# # 加载评估指标
# accuracy_metric = evaluate.load("accuracy")

# def compute_metrics(eval_pred, tokenizer):
#     logits, labels = eval_pred
#     logits_tensor = torch.tensor(logits)
#     predictions = torch.argmax(logits_tensor, dim=-1)

#     predicted_labels = []
#     true_labels = []

#     for i in range(predictions.shape[0]):
#         non_masked_indices = (labels[i] != -100).nonzero()
#         if len(non_masked_indices) > 0:  # 检查元组是否为空
#             first_label_index_array = non_masked_indices[0] # 获取元组中的 NumPy 数组
#             if len(first_label_index_array) > 0:
#                 first_label_index = first_label_index_array[0].item()
#                 predicted_token_id = predictions[i, first_label_index].item()
#                 true_token_id = labels[i, first_label_index].item()

#                 predicted_label_text = tokenizer.decode([predicted_token_id])
#                 true_label_text = tokenizer.decode([true_token_id])

#                 if predicted_label_text == '0':
#                     predicted_labels.append(0)
#                 elif predicted_label_text == '1':
#                     predicted_labels.append(1)

#                 if true_label_text == '0':
#                     true_labels.append(0)
#                 elif true_label_text == '1':
#                     true_labels.append(1)

#     if not true_labels:
#         return {}

#     accuracy = accuracy_metric.compute(predictions=predicted_labels, references=true_labels)['accuracy']
#     precision = precision_score(true_labels, predicted_labels, average='binary')
#     recall = recall_score(true_labels, predicted_labels, average='binary')
#     f1 = f1_score(true_labels, predicted_labels, average='binary')

#     try:
#         roc_auc = roc_auc_score(true_labels, predicted_labels)
#     except ValueError:
#         roc_auc = 0.5

#     return {
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1,
#         'roc_auc': roc_auc
#     }
def preprocess_function(examples, tokenizer, max_length=2100): # 添加 max_length 参数
    sentences1 = examples['Sentence1']
    sentences2 = examples['Sentence2']
    labels_int = examples['labels'] # 假设原始 label 是整数 0 或 1

    prompts = [
        f"Determine if the following two sentences are semantically equivalent. Output only '0' (not equivalent) or '1' (equivalent).\nSentence 1: {s1}\nSentence 2: {s2}\nOutput:"
        for s1, s2 in zip(sentences1, sentences2)
    ]
    label_texts = [str(l) for l in labels_int] # 将 label 转为字符串 '0' 或 '1'

    # --- 关键修改：分开 tokenize prompt 和 label，不在此处 padding ---
    # Tokenize prompts (不 padding)
    model_inputs = tokenizer(prompts, add_special_tokens=True, truncation=False, padding=False) # <--- padding=False

    # Tokenize labels (不 padding, 不加特殊 token)
    # 注意：Qwen2 instruct 的模板通常包含 <|im_end|> 等，直接跟数字可能不是最佳方式。
    # 但我们遵循原代码思路，将 label 作为要生成的文本。
    label_outputs = tokenizer(label_texts, add_special_tokens=False, truncation=False, padding=False) # <--- padding=False

    final_input_ids = []
    final_attention_mask = []
    final_labels = []

    for i in range(len(prompts)):
        prompt_ids = model_inputs['input_ids'][i]
        prompt_attention_mask = model_inputs['attention_mask'][i]
        label_ids = label_outputs['input_ids'][i]

        # 拼接 prompt 和 label
        input_ids = prompt_ids + label_ids
        attention_mask = prompt_attention_mask + [1] * len(label_ids) # label 部分的 attention mask 为 1
        # 创建 labels，将 prompt 部分 mask 掉 (-100)，只计算 label 部分的 loss
        labels = [-100] * len(prompt_ids) + label_ids

        # --- 手动截断 --- (DataCollator 也可以处理，但在这里显式截断更安全)
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            attention_mask = attention_mask[:max_length]
            # 确保 labels 最后一个 token 不是 -100 (如果截断了所有真实 label)
            # 这一步比较复杂，更简单的做法是让 DataCollator 处理截断，或者增加 max_length
            # 这里我们简单截断 labels
            labels = labels[:max_length]
            # 检查截断后是否还有有效的label，如果没有，这个样本可能不适合训练
            if all(l == -100 for l in labels):
                 print(f"Warning: Example {i} truncated, losing all valid labels. Skipping?") # 实际应用中可能需要跳过这种样本
                 continue # 可以选择跳过

        final_input_ids.append(input_ids)
        final_attention_mask.append(attention_mask)
        final_labels.append(labels)

    # 返回包含列表的字典，DataCollator 会处理 padding
    return {
        'input_ids': final_input_ids,
        'attention_mask': final_attention_mask,
        'labels': final_labels,
    }

# 加载评估指标 (保持不变)
accuracy_metric = evaluate.load("accuracy")

# --- 修改后的 compute_metrics ---
def compute_metrics(eval_pred, tokenizer):
    logits, labels = eval_pred
    # logits 可能是元组，取第一个元素
    if isinstance(logits, tuple):
        logits = logits[0]

    # 将 logits 转换为 token IDs
    # 对于 Causal LM，预测的是下一个 token，所以取最后一个非 padding/非 -100 label 位置的 logits
    predictions = np.argmax(logits, axis=-1)

    # 解码预测和标签以进行比较
    # 需要小心处理 padding (-100) 和 EOS token
    predicted_labels_text = []
    true_labels_text = []

    for i in range(labels.shape[0]):
        # 找到第一个非 -100 的 label token 的索引
        # 这是我们要预测的目标 token ('0' 或 '1')
        label_indices = np.where(labels[i] != -100)[0]
        if len(label_indices) > 0:
            target_index = label_indices[0] # 假设 label 总是紧跟在 prompt 之后

            # 获取该位置的预测 token id 和真实 token id
            predicted_token_id = predictions[i, target_index]
            true_token_id = labels[i, target_index]

            # 解码 token (忽略特殊 token)
            pred_text = tokenizer.decode(predicted_token_id, skip_special_tokens=True).strip()
            true_text = tokenizer.decode(true_token_id, skip_special_tokens=True).strip()

            # 只处理我们期望的输出 '0' 或 '1'
            if pred_text in ['0', '1']:
                predicted_labels_text.append(int(pred_text))
            else:
                # 如果模型预测了其他东西，可以视为错误，例如预测为 '0'
                # 或者根据具体情况处理，这里暂时视为 0
                 predicted_labels_text.append(0)

            if true_text in ['0', '1']:
                true_labels_text.append(int(true_text))
            else:
                # 如果真实标签解码出来不是 0 或 1，说明数据或解码有问题
                 print(f"Warning: Unexpected true label decoded: {true_text} from token id {true_token_id}")
                 # 可能需要跳过此样本或设定默认值
                 # 为避免崩溃，如果发生这种情况，我们从预测中也移除对应项
                 if len(predicted_labels_text) == len(true_labels_text) + 1:
                     predicted_labels_text.pop()
                 continue # 跳过这个有问题的样本

    if not true_labels_text or not predicted_labels_text or len(true_labels_text) != len(predicted_labels_text):
         print("Warning: No valid labels found or length mismatch in compute_metrics.")
         return {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0, 'roc_auc': 0.5} # 返回默认值

    # 计算指标
    accuracy = accuracy_metric.compute(predictions=predicted_labels_text, references=true_labels_text)['accuracy']
    try:
         precision = precision_score(true_labels_text, predicted_labels_text, average='binary', zero_division=0)
         recall = recall_score(true_labels_text, predicted_labels_text, average='binary', zero_division=0)
         f1 = f1_score(true_labels_text, predicted_labels_text, average='binary', zero_division=0)
         # ROC AUC 需要概率或得分，这里用 0/1 预测计算可能不理想，但可以计算
         # 确保至少有两个类别存在
         if len(set(true_labels_text)) > 1:
             roc_auc = roc_auc_score(true_labels_text, predicted_labels_text)
         else:
             roc_auc = 0.5 # 如果只有一个类别，无法计算 ROC AUC
    except ValueError as e:
         print(f"Error computing metrics: {e}")
         precision, recall, f1, roc_auc = 0, 0, 0, 0.5

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }

class CustomTrainer(Trainer):
    def log(self, logs):
        super().log(logs)
        # 可以根据需要添加额外的日志记录逻辑

# 训练函数
def train():
    # 初始化wandb
    wandb.init()

    # 加载预训练模型和分词器
    model_name = 'Qwen/Qwen2.5-0.5B-instruct'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # --- 设置 Pad Token ---
    # Qwen2 通常没有专门的 pad token，可以使用 eos_token 或 unk_token
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            print("Setting pad_token to eos_token")
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
             print("Setting pad_token to unk_token")
             tokenizer.pad_token = tokenizer.unk_token
        else:
            # 如果两者都没有，需要添加一个，但通常 Qwen 都有 eos
            print("Warning: No pad_token or eos_token found. Adding a new pad token.")
            raise ValueError("No pad_token or eos_token found. Please add a pad token to the tokenizer.")
            # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            # 如果添加了新 token，需要 resize 模型 embedding
            # model.resize_token_embeddings(len(tokenizer)) # 这行要在加载模型后

    # model = AutoModelForCausalLM.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16, # 如果硬件支持 bf16
        device_map='auto' # 自动分配到 GPU
    )

    # 加载数据集
    train_path = 'data/traindata_with_result.json'
    # test_path = 'data/traindata_with_result_10.json'
    # validation_path = 'data/traindata_with_result_10.json'
    test_path = 'data/testdata_with_result.json'
    validation_path = 'data/validationdata_with_result.json'
    dataset = load_data(train_path, test_path, validation_path)

    # 预处理数据集
    encoded_dataset = dataset.map(lambda x: preprocess_function(x, tokenizer), batched=True)
    train_dataset = encoded_dataset['train'].shuffle(seed=seed)

    # --- 定义 Data Collator ---
    # 使用 DataCollatorForSeq2Seq，它能正确处理 input_ids, attention_mask 和 labels 的 padding
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model, # 提供 model 可以帮助处理 shift_labels 等（虽然这里我们手动处理了）
        label_pad_token_id=-100, # 确保 label 的 padding 是 -100
        pad_to_multiple_of=8 # 可选：为了更好的 GPU 性能
    )
    # 定义训练参数
    training_args = TrainingArguments(
        output_dir='./results/qwen2.5_results_direct_label',
        evaluation_strategy="epoch",
        learning_rate=wandb.config.learning_rate,
        per_device_train_batch_size=wandb.config.per_device_train_batch_size,
        per_device_eval_batch_size=wandb.config.per_device_train_batch_size * 2,
        num_train_epochs=wandb.config.num_train_epochs,
        weight_decay=wandb.config.weight_decay,
        gradient_accumulation_steps=wandb.config.gradient_accumulation_steps, # <--- 使用 wandb.config
        lr_scheduler_type=wandb.config.lr_scheduler_type, # <--- 使用 wandb.config
        warmup_ratio=wandb.config.warmup_ratio, # <--- 使用 wandb.config
        logging_dir='./qwen_logs',
        logging_steps=500,
        report_to="wandb",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        save_total_limit=3,
        bf16=True if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else False,
        gradient_checkpointing=True, # <--- 节省显存，但会稍慢
        remove_unused_columns=False, # <--- 因为我们手动处理了列，DataCollator 需要 'labels'
    )

    # 定义Trainer
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=encoded_dataset['validation'],
        tokenizer=tokenizer,
        data_collator=data_collator, # <--- 传入 Data Collator
        compute_metrics=lambda eval_pred: compute_metrics(eval_pred, tokenizer),
    )

    # 训练模型
    trainer.train()

    # 验证模型
    eval_results_validation = trainer.evaluate(encoded_dataset['validation'])
    print("Validation Results:", eval_results_validation)

    # 测试模型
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
    trainer.save_model('./final_model_qwen2.5_direct_label')
    tokenizer.save_pretrained('./final_model_qwen2.5_direct_label') # 同时保存 tokenizer

# 启动sweep
wandb.agent(sweep_id, function=train)