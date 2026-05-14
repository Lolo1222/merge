import torch
import gc
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from datasets import load_dataset, concatenate_datasets
import evaluate
import wandb
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
import random
import os
from functools import partial

# 设置环境变量避免内存碎片化
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# 设置CUDA_VISIBLE_DEVICES环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3"
# 禁用tokenizers并行以避免死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 固定随机种子
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# 确保输出目录存在
output_dir = './results/origin_qwen2.5_results_direct_label'
log_dir = './qwen_logs'
model_save_dir = './origin_final_model_qwen2.5_direct_label'
os.makedirs(output_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)
os.makedirs(model_save_dir, exist_ok=True)

# 初始化wandb sweep (保持不变)
sweep_config = {
    'method': 'bayes',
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
            'values': [2, 3]
        },
        'weight_decay': {
            'min': 0.0,
            'max': 0.1
        },
        'gradient_accumulation_steps': {
            'values': [4]
        },
        'lr_scheduler_type': {
            'values': ["cosine"]
        },
        'warmup_ratio': {
            'values': [0.0]
        }
    },
    'max_trials': 6,
}

# 加载数据集 (保持不变)
def load_data(train_path, test_path, validation_path):
    dataset = load_dataset('json', data_files={
        'train': train_path,
        'test': test_path,
        'validation': validation_path
    })
    return dataset

# --- 修改后的数据预处理 ---
def preprocess_function(examples, tokenizer, max_length=2080):  # 添加 max_length 参数
    sentences1 = examples['Sentence1']
    sentences2 = examples['Sentence2']
    labels_int = examples['labels']  # 假设原始 label 是整数 0 或 1

    prompts = [
        f"Determine if the following two sentences are semantically equivalent. Output only '0' (not equivalent) or '1' (equivalent).\nSentence 1: {s1}\nSentence 2: {s2}\nOutput:"
        for s1, s2 in zip(sentences1, sentences2)
    ]
    label_texts = [str(l) for l in labels_int]  # 将 label 转为字符串 '0' 或 '1'

    # --- 关键修改：分开 tokenize prompt 和 label，不在此处 padding ---
    # Tokenize prompts (不 padding)
    model_inputs = tokenizer(prompts, add_special_tokens=True, truncation=False, padding=False)

    # Tokenize labels (不 padding, 不加特殊 token)
    label_outputs = tokenizer(label_texts, add_special_tokens=False, truncation=False, padding=False)

    final_input_ids = []
    final_attention_mask = []
    final_labels = []

    for i in range(len(prompts)):
        prompt_ids = model_inputs['input_ids'][i]
        prompt_attention_mask = model_inputs['attention_mask'][i]
        label_ids = label_outputs['input_ids'][i]

        # 拼接 prompt 和 label
        input_ids = prompt_ids + label_ids
        attention_mask = prompt_attention_mask + [1] * len(label_ids)  # label 部分的 attention mask 为 1
        labels = [-100] * len(prompt_ids) + label_ids

        # --- 手动截断 ---
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            attention_mask = attention_mask[:max_length]
            labels = labels[:max_length]
            if all(l == -100 for l in labels):
                 print(f"Warning: Example {i} truncated, losing all valid labels. Skipping?")

        final_input_ids.append(input_ids)
        final_attention_mask.append(attention_mask)
        final_labels.append(labels)

    return {
        'input_ids': final_input_ids,
        'attention_mask': final_attention_mask,
        'labels': final_labels,
    }

# 加载评估指标 (保持不变)
accuracy_metric = evaluate.load("accuracy")

# 新增：分批次计算评估指标函数
def compute_metrics_batch(preds, refs):
    # 计算指标
    accuracy = accuracy_metric.compute(predictions=preds, references=refs)['accuracy']
    try:
        precision = precision_score(refs, preds, average='binary', zero_division=0)
        recall = recall_score(refs, preds, average='binary', zero_division=0)
        f1 = f1_score(refs, preds, average='binary', zero_division=0)
    except ValueError as e:
        print(f"计算指标时出错: {e}")
        precision, recall, f1 = 0, 0, 0

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }

# 新增：用于在训练期间分批评估的函数
def batch_evaluate(model, eval_dataset, tokenizer, batch_size=1, chunk_size=200):
    """以小批次方式评估模型，减少内存使用"""
    model.eval()
    
    # 收集所有预测和真实标签
    all_predictions = []
    all_references = []
    
    # 配置数据收集器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8
    )
    
    # 分批处理和评估
    num_samples = len(eval_dataset)
    for start_idx in range(0, num_samples, chunk_size):
        # 清理内存
        gc.collect()
        torch.cuda.empty_cache()
        
        end_idx = min(start_idx + chunk_size, num_samples)
        # print(f"\n处理并评估样本 {start_idx} 到 {end_idx}...")
        
        # 选择当前批次的数据
        current_chunk = eval_dataset.select(range(start_idx, end_idx))
        
        # 分批处理当前块
        processed_batches = []
        sub_batch_size = 100  # 减小子批处理大小以降低内存使用
        for i in range(0, len(current_chunk), sub_batch_size):
            sub_end_idx = min(i + sub_batch_size, len(current_chunk))
            batch = current_chunk.select(range(i, sub_end_idx))
            processed_batches.append(batch)
        
        # 合并处理后的批次
        if len(processed_batches) > 1:
            current_processed = concatenate_datasets(processed_batches)
        else:
            current_processed = processed_batches[0]
        
        # 创建dataloader
        from torch.utils.data import DataLoader
        eval_dataloader = DataLoader(
            current_processed, 
            batch_size=batch_size, 
            collate_fn=data_collator,
            shuffle=False
        )
        
        # 处理每个批次
        for batch_idx, batch in enumerate(eval_dataloader):
            # 将批次移至设备
            batch = {k: v.to(model.device) for k, v in batch.items()}
            
            # 推理
            with torch.no_grad():
                outputs = model(**batch)
                logits = outputs.logits
            
            # 处理预测结果和标签
            labels = batch["labels"].cpu().numpy()
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            
            # 对于每个样本，找到第一个非-100的标签位置
            for i in range(labels.shape[0]):
                label_indices = np.where(labels[i] != -100)[0]
                if len(label_indices) > 0:
                    target_index = label_indices[0]
                    
                    # 获取预测和真实标签
                    pred_token_id = preds[i, target_index]
                    true_token_id = labels[i, target_index]
                    
                    # 解码标记
                    pred_text = tokenizer.decode(pred_token_id, skip_special_tokens=True).strip()
                    true_text = tokenizer.decode(true_token_id, skip_special_tokens=True).strip()
                    
                    if pred_text in ['0', '1']:
                        all_predictions.append(int(pred_text))
                    else:
                        all_predictions.append(0)
                    
                    if true_text in ['0', '1']:
                        all_references.append(int(true_text))
                    else:
                        if len(all_predictions) > len(all_references):
                            all_predictions.pop()
            
            # 每10个批次打印进度
            # if batch_idx % 10 == 0:
                # print(f"    已处理 {batch_idx}/{len(eval_dataloader)} 批次")
    
    # 计算整体指标
    if all_predictions and all_references and len(all_predictions) == len(all_references):
        final_metrics = compute_metrics_batch(all_predictions, all_references)
        
        # 打印结果
        # print("\n评估结果:")
        # for metric_name, value in final_metrics.items():
        #     print(f"{metric_name}: {value:.4f}")
        
        return final_metrics
    else:
        print("警告: 未能收集到足够的预测结果和真实标签进行评估。")
        return {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0}

# 自定义Trainer类，重写评估方法
class CustomTrainer(Trainer):
    def log(self, logs):
        super().log(logs)
    
    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        # 使用分批评估方法替代原始评估
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        
        # 使用batch_evaluate进行分批评估
        metrics = batch_evaluate(
            model=self.model,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            batch_size=1,  # 小批次以减少内存使用
            chunk_size=200  # 分块大小
        )
        
        # 添加前缀
        metrics = {f"{metric_key_prefix}_{k}" if k != "loss" else f"{metric_key_prefix}/loss": v for k, v in metrics.items()}
        
        # 记录到wandb
        self.log(metrics)
        
        # 返回以供Trainer内部使用
        return metrics

# 训练函数
def train(config=None):  # 接受 config 参数用于 sweep
    wandb.init() # 使用 sweep 提供的 config
    
    # --- 加载预训练模型和分词器 ---
    model_name = 'Qwen/Qwen2.5-0.5B-instruct'
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            print("Setting pad_token to eos_token")
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            print("Setting pad_token to unk_token")
            tokenizer.pad_token = tokenizer.unk_token
        else:
            print("Warning: No pad_token or eos_token found. Adding a new pad token.")
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        max_memory={i: "18GiB" for i in range(3)},  # 为每个GPU分配内存
    )

    model.config.pad_token_id = tokenizer.pad_token_id

    # 加载数据集 (保持不变)
    train_path = 'data/traindata_with_result.json'
    test_path = 'data/testdata_with_result.json'
    validation_path = 'data/validationdata_with_result_500.json'
    dataset = load_data(train_path, test_path, validation_path)

    # 预处理数据集
    preprocess_with_tokenizer = partial(preprocess_function, tokenizer=tokenizer, max_length=2080)
    encoded_dataset = dataset.map(preprocess_with_tokenizer, batched=True, remove_columns=dataset['train'].column_names)
    train_dataset = encoded_dataset['train'].shuffle(seed=seed)
    eval_dataset = encoded_dataset['validation']
    test_dataset = encoded_dataset['test']

    # --- 定义 Data Collator ---
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8
    )

    # 定义训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        learning_rate=wandb.config.learning_rate,
        per_device_train_batch_size=wandb.config.per_device_train_batch_size,
        per_device_eval_batch_size=1,  # 减小评估批次大小
        num_train_epochs=wandb.config.num_train_epochs,
        weight_decay=wandb.config.weight_decay,
        gradient_accumulation_steps=wandb.config.gradient_accumulation_steps,
        lr_scheduler_type=wandb.config.lr_scheduler_type,
        warmup_ratio=wandb.config.warmup_ratio,
        logging_dir=log_dir,
        logging_steps=500,
        report_to="wandb",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        save_total_limit=5,
        bf16=True if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else False,
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,  # 避免多进程导致的问题
        dataloader_pin_memory=False,  # 减少内存使用
    )

    # 定义Trainer
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # 训练模型
    trainer.train()

    # 验证模型 (加载了最佳模型)
    print("\n在验证集上评估最终模型...")
    eval_results_validation = trainer.evaluate(eval_dataset=eval_dataset)
    print("验证集结果:", eval_results_validation)

    # 测试模型 (使用加载的最佳模型)
    print("\n在测试集上评估最终模型...")
    eval_results_test = trainer.evaluate(eval_dataset=test_dataset)
    print("测试集结果:", eval_results_test)

    # 将测试集结果记录到wandb
    wandb.log({
        "test/accuracy": eval_results_test.get('eval_accuracy', 0),
        "test/precision": eval_results_test.get('eval_precision', 0),
        "test/recall": eval_results_test.get('eval_recall', 0),
        "test/f1": eval_results_test.get('eval_f1', 0),
        "test/loss": eval_results_test.get('eval_loss', 0),
    })

    # 保存模型
    print(f"保存最终模型到 {model_save_dir}")
    trainer.save_model(model_save_dir)
    tokenizer.save_pretrained(model_save_dir)

    wandb.finish()  # 结束 W&B run

# 启动 sweep 或单次运行
sweep_id = wandb.sweep(sweep_config, project="qwen2.5-finetuneHyperparams-3090sentence-equivalence-sweep-direct-label")
wandb.agent(sweep_id, function=lambda: train(), count=sweep_config['max_trials'])