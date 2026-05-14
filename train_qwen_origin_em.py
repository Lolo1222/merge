import torch
import gc
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from datasets import load_dataset, concatenate_datasets, Dataset, Features, Value
import evaluate
import wandb
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
import random
import os
from functools import partial
from tqdm.auto import tqdm # 用于进度条
import math
# import nltk # 可选，用于更复杂的句子切分
# nltk.download('punkt') # 如果使用nltk，需要下载

# --- 设置和之前的代码保持一致 ---
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3" # 根据你的GPU设置
os.environ["TOKENIZERS_PARALLELISM"] = "false"

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# --- 目录设置 (根据需要调整EM流程的输出目录) ---
initial_output_dir = './results/origin_qwen2.5_results_direct_label'
initial_log_dir = './qwen_logs'
initial_model_save_dir = './origin_final_model_qwen2.5_direct_label'
em_output_base_dir = './results/em_qwen2.5_results' # EM 结果基目录
em_model_base_dir = './em_final_model_qwen2.5'   # EM 模型基目录

os.makedirs(initial_output_dir, exist_ok=True)
os.makedirs(initial_log_dir, exist_ok=True)
os.makedirs(initial_model_save_dir, exist_ok=True)
os.makedirs(em_output_base_dir, exist_ok=True)
os.makedirs(em_model_base_dir, exist_ok=True)

# --- wandb sweep 配置 (保持不变) ---
sweep_config = {
    'method': 'bayes',
    'metric': {
        'name': 'eval/f1',
        'goal': 'maximize'
    },
    'parameters': {
        'learning_rate': {'min': 1e-6, 'max': 5e-5},
        'per_device_train_batch_size': {'values': [4]},
        'num_train_epochs': {'values': [2, 3]}, # 初始训练的 Epochs
        'weight_decay': {'min': 0.0, 'max': 0.1},
        'gradient_accumulation_steps': {'values': [4]},
        'lr_scheduler_type': {'values': ["cosine"]},
        'warmup_ratio': {'values': [0.0]}
    },
    'max_trials': 6,
}

# --- 加载数据集函数 (保持不变) ---
def load_data(train_path, test_path, validation_path):
    dataset = load_dataset('json', data_files={
        'train': train_path,
        'test': test_path,
        'validation': validation_path
    })
    # --- 增加一个索引列，方便后续追踪和重建数据集 ---
    def add_index(example, idx):
        example['original_index'] = idx
        return example
    dataset = dataset.map(add_index, with_indices=True)
    return dataset

# --- 数据预处理函数 (保持不变) ---
def preprocess_function(examples, tokenizer, max_length=2080):
    sentences1 = examples['Sentence1']
    sentences2 = examples['Sentence2']
    # 检查 labels 是否存在，并且是 list 或 ndarray
    if 'labels' not in examples or not isinstance(examples['labels'], (list, np.ndarray)):
         # 如果 EM 移除了所有样本，可能会出现空 batch
         if not sentences1 or not sentences2:
             return {'input_ids': [], 'attention_mask': [], 'labels': []}
         # print("Warning: 'labels' key missing or not iterable in batch. Returning empty.")
         # 尝试从其他地方获取 labels，如果不行则跳过这个 batch
         # 这里我们假设如果 labels 缺失，则无法处理
         raise ValueError("Missing 'labels' in examples or it's not iterable.")
         # return {'input_ids': [], 'attention_mask': [], 'labels': []}


    labels_int = examples['labels']

    prompts = [
        f"Determine if the following two sentences are semantically equivalent. Output only '0' (not equivalent) or '1' (equivalent).\nSentence 1: {s1}\nSentence 2: {s2}\nOutput:"
        for s1, s2 in zip(sentences1, sentences2)
    ]
    label_texts = [str(l) for l in labels_int]

    model_inputs = tokenizer(prompts, add_special_tokens=True, truncation=False, padding=False)
    label_outputs = tokenizer(label_texts, add_special_tokens=False, truncation=False, padding=False)

    final_input_ids = []
    final_attention_mask = []
    final_labels = []

    for i in range(len(prompts)):
        prompt_ids = model_inputs['input_ids'][i]
        prompt_attention_mask = model_inputs['attention_mask'][i]
        label_ids = label_outputs['input_ids'][i]

        input_ids = prompt_ids + label_ids
        attention_mask = prompt_attention_mask + [1] * len(label_ids)
        labels = [-100] * len(prompt_ids) + label_ids

        if len(input_ids) > max_length:
            print(f"Warning: Example {i} truncated, losing all valid labels.")
            input_ids = input_ids[:max_length]
            attention_mask = attention_mask[:max_length]
            labels = labels[:max_length]
            # 保留末尾的 label token (如果存在)
            if labels[-1] == -100 and len(label_ids) > 0:
                 labels[-1] = label_ids[-1] # 尝试保留最后一个label token

            # if all(l == -100 for l in labels):
            #      print(f"Warning: Example {i} truncated, losing all valid labels.")


        final_input_ids.append(input_ids)
        final_attention_mask.append(attention_mask)
        final_labels.append(labels)

    # 确保返回的字典包含所有必要的键
    batch = {
        'input_ids': final_input_ids,
        'attention_mask': final_attention_mask,
        'labels': final_labels
    }
    # 如果存在 original_index，也一并返回
    if 'original_index' in examples:
        batch['original_index'] = examples['original_index']
    return batch

# --- 评估指标相关函数 (保持不变) ---
accuracy_metric = evaluate.load("accuracy")

def compute_metrics_batch(preds, refs):
    accuracy = accuracy_metric.compute(predictions=preds, references=refs)['accuracy']
    try:
        precision = precision_score(refs, preds, average='binary', zero_division=0)
        recall = recall_score(refs, preds, average='binary', zero_division=0)
        f1 = f1_score(refs, preds, average='binary', zero_division=0)
    except ValueError as e:
        print(f"计算指标时出错: {e}")
        precision, recall, f1 = 0, 0, 0
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1}

def batch_evaluate(model, eval_dataset, tokenizer, batch_size=4, chunk_size=200): # 增加 batch_size
    model.eval()
    all_predictions = []
    all_references = []
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8
    )
    from torch.utils.data import DataLoader

    eval_dataloader = DataLoader(
         eval_dataset,
         batch_size=batch_size, # 使用参数 batch_size
         collate_fn=data_collator,
         shuffle=False
    )

    print(f"Starting evaluation with batch size: {batch_size}, num samples: {len(eval_dataset)}")
    # progress_bar = tqdm(eval_dataloader, desc="Evaluating", leave=False)

    processed_samples = 0
    for batch_idx, batch in enumerate(eval_dataloader):
        # print(f"Evaluating batch {batch_idx+1}/{len(eval_dataloader)}")
        gc.collect()
        torch.cuda.empty_cache()

        try:
            batch = {k: v.to(model.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

            with torch.no_grad():
                outputs = model(**batch)
                logits = outputs.logits

            labels = batch["labels"].cpu().numpy()
            preds = torch.argmax(logits, dim=-1).cpu().numpy()

            for i in range(labels.shape[0]):
                label_indices = np.where(labels[i] != -100)[0]
                if len(label_indices) > 0:
                    target_index = label_indices[0] # 看第一个label token
                    pred_token_id = preds[i, target_index]
                    true_token_id = labels[i, target_index]

                    pred_text = tokenizer.decode(pred_token_id, skip_special_tokens=True).strip()
                    true_text = tokenizer.decode(true_token_id, skip_special_tokens=True).strip()

                    # 检查解码后的文本是否为 '0' 或 '1'
                    try:
                        pred_val = int(pred_text)
                        true_val = int(true_text)
                        if pred_val in [0, 1] and true_val in [0, 1]:
                            all_predictions.append(pred_val)
                            all_references.append(true_val)
                        # else:
                            # print(f"Warning: Decoded pred '{pred_text}' or true '{true_text}' not '0' or '1'. Skipping.")
                    except ValueError:
                        # print(f"Warning: Could not convert pred '{pred_text}' or true '{true_text}' to int. Using heuristic.")
                         # 启发式：如果模型输出了非'0'非'1'的东西，可能是不等价？或者给一个默认值？
                         # 这里我们选择如果无法解析，则认为预测错误（或与标签不符），但仍记录标签
                        if true_text in ['0', '1']:
                             all_references.append(int(true_text))
                             # 预测错误，选择与真实标签相反的值
                             all_predictions.append(1 - int(true_text))

            processed_samples += labels.shape[0]
            # print(f"Processed {processed_samples}/{len(eval_dataset)} samples.")

        except Exception as e:
            print(f"Error during evaluation batch {batch_idx}: {e}")
            print(f"Batch keys: {batch.keys()}")
            if 'input_ids' in batch:
                print(f"Input IDs shape: {batch['input_ids'].shape}")
            gc.collect()
            torch.cuda.empty_cache()
            # continue # 跳过这个batch

    # progress_bar.close()
    print(f"Evaluation finished. Collected {len(all_predictions)} predictions and {len(all_references)} references.")

    if all_predictions and all_references and len(all_predictions) == len(all_references):
        final_metrics = compute_metrics_batch(all_predictions, all_references)
        print("\nEvaluation results:")
        for metric_name, value in final_metrics.items():
            print(f"{metric_name}: {value:.4f}")
        return final_metrics
    else:
        print("Warning: Not enough valid predictions/references collected for evaluation.")
        return {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0}


# --- 自定义Trainer (保持不变) ---
class CustomTrainer(Trainer):
    def log(self, logs):
        # 过滤掉 non-scalar value (例如 histograms)
        scalar_logs = {k: v for k, v in logs.items() if isinstance(v, (int, float))}
        super().log(scalar_logs)

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        eval_batch_size = self.args.per_device_eval_batch_size

        # 确保 eval_dataset 是 Dataset 类型
        if not isinstance(eval_dataset, torch.utils.data.Dataset):
             # print(f"Warning: eval_dataset is of type {type(eval_dataset)}. Attempting conversion.")
             # 尝试转换，如果失败则报错
             try:
                  eval_dataset = Dataset.from_dict(eval_dataset.to_dict()) # 假设它有 to_dict 方法
             except Exception as e:
                  print(f"Error converting eval_dataset: {e}")
                  return {"eval_loss": 0.0, "eval_f1": 0.0} # 返回默认值

        # 调用分批评估函数
        metrics = batch_evaluate(
            model=self.model,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            batch_size=eval_batch_size,
            # chunk_size=200 # batch_evaluate 内部不再需要 chunk_size
        )

        # 添加前缀并格式化
        metrics_formatted = {}
        for k, v in metrics.items():
             metrics_formatted[f"{metric_key_prefix}/{k}"] = v # wandb 偏好的格式

        # 添加损失（如果可用） - Trainer 通常会计算这个，但我们这里模拟
        # loss = 0.0 # 你可能需要一种方法来计算或传递损失
        # metrics_formatted[f"{metric_key_prefix}/loss"] = loss
        # metrics_formatted[f"{metric_key_prefix}/runtime"] = 0.0 # 模拟
        # metrics_formatted[f"{metric_key_prefix}/samples_per_second"] = 0.0 # 模拟
        # metrics_formatted[f"{metric_key_prefix}/steps_per_second"] = 0.0 # 模拟

        self.log(metrics_formatted)
        return metrics_formatted # 返回 wandb 偏好的格式


# --- 初始训练函数 (用于 sweep 或单次初始训练) ---
def initial_train(config=None, run_name="initial_run"):
    if config is None: # 如果不是 sweep run, 使用默认或固定配置
         config = {
             'learning_rate': 2e-5,
             'per_device_train_batch_size': 4,
             'num_train_epochs': 3,
             'weight_decay': 0.01,
             'gradient_accumulation_steps': 4,
             'lr_scheduler_type': "cosine",
             'warmup_ratio': 0.0
         }
         wandb.init(project="qwen2.5-sentence-equivalence", name=run_name, config=config)
    else:
         wandb.init(config=config) # sweep 会提供 config

    current_config = wandb.config # 获取当前运行的配置

    # --- 加载模型和分词器 ---
    model_name = 'Qwen/Qwen2.5-0.5B-instruct'
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token else '[PAD]'
        print(f"Set pad_token to: {tokenizer.pad_token}")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        # max_memory 调整为适合你的 GPU
        max_memory={i: "18GiB" for i in range(torch.cuda.device_count())},
    )
    # 如果模型没有pad_token_id，从tokenizer设置
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    # 确保模型内部的 embedding size 与 tokenizer 词汇表大小一致 (如果添加了新 token)
    model.resize_token_embeddings(len(tokenizer))

    # --- 加载和预处理数据 ---
    train_path = 'data/traindata_with_result.json'
    test_path = 'data/testdata_with_result.json'
    validation_path = 'data/validationdata_with_result_500.json'
    dataset = load_data(train_path, test_path, validation_path)

    preprocess_with_tokenizer = partial(preprocess_function, tokenizer=tokenizer, max_length=2080)
    # 移除原始列，保留 'input_ids', 'attention_mask', 'labels', 'original_index'
    remove_cols = [col for col in dataset['train'].column_names if col not in ['input_ids', 'attention_mask', 'labels', 'original_index']]
    encoded_dataset = dataset.map(preprocess_with_tokenizer, batched=True, remove_columns=remove_cols)

    train_dataset = encoded_dataset['train'].shuffle(seed=seed)
    eval_dataset = encoded_dataset['validation']
    test_dataset = encoded_dataset['test'] # 保留测试集以供最终评估

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8
    )

    # --- 定义训练参数 ---
    training_args = TrainingArguments(
        output_dir=initial_output_dir,
        evaluation_strategy="epoch",
        learning_rate=current_config.learning_rate,
        per_device_train_batch_size=current_config.per_device_train_batch_size,
        per_device_eval_batch_size=4, # 稍微增大评估批次大小
        num_train_epochs=current_config.num_train_epochs,
        weight_decay=current_config.weight_decay,
        gradient_accumulation_steps=current_config.gradient_accumulation_steps,
        lr_scheduler_type=current_config.lr_scheduler_type,
        warmup_ratio=current_config.warmup_ratio,
        logging_dir=initial_log_dir,
        logging_steps=100, # 更频繁地记录日志
        report_to="wandb",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval/f1", # 使用 wandb 偏好的格式
        greater_is_better=True,
        save_total_limit=2,
        bf16=True if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else False,
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        remove_unused_columns=False, # 我们需要 original_index
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("--- Starting Initial Training ---")
    trainer.train()

    # --- 评估最佳模型 ---
    print("\nEvaluating best model on Validation Set...")
    eval_results_validation = trainer.evaluate(eval_dataset=eval_dataset)
    print("Validation Set Results:", eval_results_validation)

    print("\nEvaluating best model on Test Set...")
    # 需要重新加载测试集并预处理，因为 encoded_dataset 可能只包含训练和验证
    raw_test_dataset = load_data(train_path, test_path, validation_path)['test']
    remove_cols_test = [col for col in raw_test_dataset.column_names if col not in ['input_ids', 'attention_mask', 'labels', 'original_index']]
    final_test_dataset = raw_test_dataset.map(preprocess_with_tokenizer, batched=True, remove_columns=remove_cols_test)

    eval_results_test = trainer.evaluate(eval_dataset=final_test_dataset, metric_key_prefix="test") # 使用 test 前缀
    print("Test Set Results:", eval_results_test)

    # 将测试结果记录到 wandb summary
    wandb.summary.update({
         "best_test_accuracy": eval_results_test.get('test/accuracy', 0),
         "best_test_precision": eval_results_test.get('test/precision', 0),
         "best_test_recall": eval_results_test.get('test/recall', 0),
         "best_test_f1": eval_results_test.get('test/f1', 0),
     })


    print(f"Saving the best initial model to {initial_model_save_dir}")
    trainer.save_model(initial_model_save_dir)
    tokenizer.save_pretrained(initial_model_save_dir)

    wandb.finish()
    print("--- Initial Training Finished ---")
    # 返回最佳模型的路径，用于EM
    return initial_model_save_dir, current_config # 返回路径和使用的配置

# ============================================================
#               EM Algorithm Implementation
# ============================================================

# --- Helper function to identify multi-sentence samples ---
def is_multi_sentence_sample(example):
    # 假设包含 '\n' 的是多句子样本
    return '\n' in example['Sentence1'] or '\n' in example['Sentence2']

# --- Helper function to get sub-sentence pairs ---
def get_sub_sentence_pairs(s1, s2):
    # 使用 '\n' 分割子句，过滤空字符串
    sub_s1 = [s.strip() for s in s1.split('\n') if s.strip()]
    sub_s2 = [s.strip() for s in s2.split('\n') if s.strip()]
    pairs = []
    if not sub_s1 or not sub_s2: # 如果分割后某一方为空，则无法构成对
        return pairs
    for sub1 in sub_s1:
        for sub2 in sub_s2:
            pairs.append((sub1, sub2))
    return pairs

# --- E-step: Clean data based on model confidence ---
def clean_data_e_step(model, tokenizer, original_train_dataset, threshold=0.9, batch_size=16, max_length=2080):
    print(f"\n--- Starting E-step (Data Cleaning) with threshold {threshold} ---")
    model.eval()
    device = model.device
    token_id_1 = tokenizer('1', add_special_tokens=False).input_ids[0]

    # 保存清理后的样本 (使用字典，键为 original_index)
    cleaned_samples_dict = {}
    # 先将所有单句子样本加入
    single_sentence_samples = original_train_dataset.filter(lambda x: not is_multi_sentence_sample(x))
    for sample in single_sentence_samples:
         cleaned_samples_dict[sample['original_index']] = sample

    print(f"Found {len(single_sentence_samples)} single-sentence samples.")

    # 处理多句子样本
    multi_sentence_samples = original_train_dataset.filter(is_multi_sentence_sample)
    num_multi_samples = len(multi_sentence_samples)
    print(f"Processing {num_multi_samples} multi-sentence samples...")

    sub_pairs_to_predict = [] # 存储所有需要预测的子句对及其来源信息
    original_multi_samples_dict = {s['original_index']: s for s in multi_sentence_samples} # 方便查找原始样本

    for sample in tqdm(multi_sentence_samples, desc="Generating sub-pairs"):
        original_index = sample['original_index']
        sub_pairs = get_sub_sentence_pairs(sample['Sentence1'], sample['Sentence2'])
        if not sub_pairs: # 如果没有有效的子句对
             cleaned_samples_dict[original_index] = sample # 保留原始样本
             continue

        for sub_s1, sub_s2 in sub_pairs:
             prompt = f"Determine if the following two sentences are semantically equivalent. Output only '0' (not equivalent) or '1' (equivalent).\nSentence 1: {sub_s1}\nSentence 2: {sub_s2}\nOutput:"
             sub_pairs_to_predict.append({
                 'original_index': original_index,
                 'prompt': prompt,
                 'sub_s1': sub_s1,
                 'sub_s2': sub_s2
             })

    if not sub_pairs_to_predict:
        print("No sub-sentence pairs generated from multi-sentence samples.")
        # 合并单句样本和未改变的多句样本
        final_cleaned_list = list(cleaned_samples_dict.values())
        if not final_cleaned_list:
             print("Warning: No samples remaining after E-step filtering.")
             # 返回一个空的或者包含结构的最小数据集
             return Dataset.from_dict({'Sentence1':[], 'Sentence2':[], 'labels':[], 'original_index':[]}, features=original_train_dataset.features)

        return Dataset.from_list(final_cleaned_list)


    # 批量预测子句对的等价概率
    print(f"Predicting equivalence for {len(sub_pairs_to_predict)} sub-pairs in batches of {batch_size}...")
    results = {} # 存储每个原始样本最高置信度的等价子句对 {original_index: (prob, sub_s1, sub_s2)}

    model.eval() # 确保模型在评估模式
    with torch.no_grad():
        for i in tqdm(range(0, len(sub_pairs_to_predict), batch_size), desc="Predicting sub-pairs"):
            batch_data = sub_pairs_to_predict[i:i+batch_size]
            prompts = [item['prompt'] for item in batch_data]

            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)

            # 注意: 对于Causal LM, 我们关心的是模型在 prompt 末尾预测 '1' 的概率
            outputs = model(**inputs)
            logits = outputs.logits # Shape: (batch_size, seq_len, vocab_size)

            # 获取最后一个 token (对应于 'Output:' 后面) 的 logits
            last_token_logits = logits[:, -1, :] # Shape: (batch_size, vocab_size)
            probs = torch.softmax(last_token_logits, dim=-1) # Shape: (batch_size, vocab_size)

            # 获取预测为 '1' 的概率
            prob_1 = probs[:, token_id_1].cpu().numpy() # Shape: (batch_size,)

            # 更新结果字典
            for j, item in enumerate(batch_data):
                original_idx = item['original_index']
                current_prob = prob_1[j]

                if current_prob > threshold: # 只考虑高于阈值的等价预测
                    if original_idx not in results or current_prob > results[original_idx][0]:
                        results[original_idx] = (current_prob, item['sub_s1'], item['sub_s2'])

            # 清理显存
            del inputs, outputs, logits, probs, last_token_logits
            gc.collect()
            torch.cuda.empty_cache()


    # 根据预测结果修改多句子样本
    print("Updating multi-sentence samples based on predictions...")
    removed_pairs_count = 0
    for original_idx, original_sample in tqdm(original_multi_samples_dict.items(), desc="Cleaning multi-samples"):
        if original_idx in results: # 找到了高置信度的等价子句对
            prob, sub_s1_to_remove, sub_s2_to_remove = results[original_idx]
            # print(f"Index {original_idx}: Found equivalent pair ('{sub_s1_to_remove}', '{sub_s2_to_remove}') with prob {prob:.4f}. Removing.")

            # 从 Sentence1 和 Sentence2 中移除这对子句
            current_sub_s1 = [s.strip() for s in original_sample['Sentence1'].split('\n') if s.strip()]
            current_sub_s2 = [s.strip() for s in original_sample['Sentence2'].split('\n') if s.strip()]

            new_sub_s1 = []
            removed1 = False
            for s in current_sub_s1:
                if s == sub_s1_to_remove and not removed1:
                    removed1 = True # 只移除第一个匹配项
                else:
                    new_sub_s1.append(s)

            new_sub_s2 = []
            removed2 = False
            for s in current_sub_s2:
                if s == sub_s2_to_remove and not removed2:
                     removed2 = True # 只移除第一个匹配项
                else:
                     new_sub_s2.append(s)

            # 只有在两边都成功移除时才更新，并且确保更新后不为空
            if removed1 and removed2 and new_sub_s1 and new_sub_s2:
                 cleaned_sample = original_sample.copy()
                 cleaned_sample['Sentence1'] = "\n".join(new_sub_s1)
                 cleaned_sample['Sentence2'] = "\n".join(new_sub_s2)
                 # 注意：移除子句后，原始的 'labels' 可能不再完全准确，但我们保留它用于训练
                 cleaned_samples_dict[original_idx] = cleaned_sample
                 removed_pairs_count += 1
            else:
                 # print(f"Index {original_idx}: Failed to remove pair or resulted in empty sentence. Keeping original.")
                 cleaned_samples_dict[original_idx] = original_sample # 保留原始样本

        else: # 没有找到高置信度的等价对
            cleaned_samples_dict[original_idx] = original_sample # 保留原始样本


    print(f"E-step finished. Removed {removed_pairs_count} high-confidence equivalent sub-pairs.")

    # 从字典构建最终的 Dataset
    final_cleaned_list = list(cleaned_samples_dict.values())

    if not final_cleaned_list:
         print("Warning: No samples remaining after E-step cleaning.")
         # 返回一个空的或者包含结构的最小数据集
         # 确保 Features 匹配原始数据集
         return Dataset.from_dict({'Sentence1':[], 'Sentence2':[], 'labels':[], 'original_index':[]}, features=original_train_dataset.features)


    # 使用原始数据集的 Features 创建新的 Dataset
    cleaned_dataset = Dataset.from_list(final_cleaned_list, features=original_train_dataset.features)
    print(f"Cleaned dataset size: {len(cleaned_dataset)}")

    return cleaned_dataset


# --- M-step: Fine-tune model on cleaned data ---
def m_step_finetune(model_path, tokenizer_path, train_dataset, eval_dataset, test_dataset, em_iter, training_config, base_output_dir, base_model_dir):
    print(f"\n--- Starting M-step (Fine-tuning) for EM Iteration {em_iter} ---")

    output_dir = os.path.join(base_output_dir, f"em_iter_{em_iter}")
    model_save_dir = os.path.join(base_model_dir, f"em_iter_{em_iter}")
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # --- 加载上一轮的模型和分词器 ---
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    # 确保 pad_token 设置正确
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token else '[PAD]'

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        max_memory={i: "18GiB" for i in range(torch.cuda.device_count())}, # 根据需要调整
    )
    if model.config.pad_token_id is None:
         model.config.pad_token_id = tokenizer.pad_token_id
    model.resize_token_embeddings(len(tokenizer))


    # --- 预处理数据集 ---
    # 注意：这里我们直接使用 E-step 返回的、已经包含 ['Sentence1', 'Sentence2', 'labels', 'original_index'] 的 train_dataset
    # 只需要应用 preprocess_function 将其转换为 input_ids 等
    preprocess_with_tokenizer = partial(preprocess_function, tokenizer=tokenizer, max_length=2080)

    # 移除原始列，保留 'input_ids', 'attention_mask', 'labels'
    # 注意：如果 train_dataset 已经是预处理过的格式，这里的 remove_columns 可能需要调整
    if 'input_ids' not in train_dataset.column_names:
         remove_cols_train = [col for col in train_dataset.column_names if col not in ['input_ids', 'attention_mask', 'labels']]
         encoded_train_dataset = train_dataset.map(preprocess_with_tokenizer, batched=True, remove_columns=remove_cols_train)
    else:
         # 如果已经是 ['input_ids', 'attention_mask', 'labels'] 格式，则无需再次处理
         encoded_train_dataset = train_dataset

    # 确保 eval 和 test 数据集也经过相同的预处理 (如果它们还不是 encoded 格式)
    if 'input_ids' not in eval_dataset.column_names:
         remove_cols_eval = [col for col in eval_dataset.column_names if col not in ['input_ids', 'attention_mask', 'labels']]
         encoded_eval_dataset = eval_dataset.map(preprocess_with_tokenizer, batched=True, remove_columns=remove_cols_eval)
    else:
         encoded_eval_dataset = eval_dataset

    if 'input_ids' not in test_dataset.column_names:
         remove_cols_test = [col for col in test_dataset.column_names if col not in ['input_ids', 'attention_mask', 'labels']]
         encoded_test_dataset = test_dataset.map(preprocess_with_tokenizer, batched=True, remove_columns=remove_cols_test)
    else:
         encoded_test_dataset = test_dataset


    # --- 定义 Data Collator ---
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8
    )

    # --- 定义训练参数 (使用传入的 config，但修改输出目录和 epochs) ---
    # M-step 通常只训练少量 epoch，例如 1 epoch
    m_step_epochs = 1 # 或者可以设置为参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch", # 每个 M-step 后评估
        learning_rate=training_config['learning_rate'],
        per_device_train_batch_size=training_config['per_device_train_batch_size'],
        per_device_eval_batch_size=4, # 评估 batch size
        num_train_epochs=m_step_epochs, # M-step 的 Epoch 数
        weight_decay=training_config['weight_decay'],
        gradient_accumulation_steps=training_config['gradient_accumulation_steps'],
        lr_scheduler_type=training_config['lr_scheduler_type'],
        warmup_ratio=training_config['warmup_ratio'],
        logging_dir=log_dir,
        logging_steps=50, # M-step 可以更频繁记录
        report_to="wandb", # 继续记录到 wandb
        save_strategy="epoch", # 每个 M-step 保存模型
        load_best_model_at_end=False, # M-step 不需要加载最佳，因为只训练一步
        metric_for_best_model="eval/f1",
        greater_is_better=True,
        save_total_limit=1, # 只保留当前 M-step 的模型
        bf16=True if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else False,
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        remove_unused_columns=False, # 我们可能处理了原始数据，所以设为False
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=encoded_train_dataset.shuffle(seed=seed), # 每个M-step重新shuffle
        eval_dataset=encoded_eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # --- 训练 (M-step) ---
    trainer.train()

    # --- 评估 ---
    print(f"\nEvaluating model after EM Iteration {em_iter} on Validation Set...")
    eval_results_validation = trainer.evaluate(eval_dataset=encoded_eval_dataset)
    print(f"Validation Set Results (EM Iter {em_iter}):", eval_results_validation)

    print(f"\nEvaluating model after EM Iteration {em_iter} on Test Set...")
    eval_results_test = trainer.evaluate(eval_dataset=encoded_test_dataset, metric_key_prefix="test")
    print(f"Test Set Results (EM Iter {em_iter}):", eval_results_test)

    # 记录到 wandb (包括 EM 迭代次数)
    log_metrics = {f"em_{em_iter}_{k}": v for k, v in eval_results_validation.items()}
    log_metrics.update({f"em_{em_iter}_{k}": v for k, v in eval_results_test.items()})
    wandb.log(log_metrics)

    # 更新 wandb summary
    wandb.summary[f"em_{em_iter}_val_f1"] = eval_results_validation.get('eval/f1', 0)
    wandb.summary[f"em_{em_iter}_test_f1"] = eval_results_test.get('test/f1', 0)


    # --- 保存 M-step 的模型和分词器 ---
    print(f"Saving M-step model for EM iteration {em_iter} to {model_save_dir}")
    trainer.save_model(model_save_dir)
    tokenizer.save_pretrained(model_save_dir)

    print(f"--- M-step for EM Iteration {em_iter} Finished ---")
    return model_save_dir # 返回新模型的路径

# --- EM 主循环 ---
def run_em_finetuning(
    initial_model_dir,
    initial_training_config, # 从初始训练获取的最佳配置
    train_path, test_path, validation_path,
    em_iterations=3,
    e_step_threshold=0.95, # E-step 概率阈值
    e_step_batch_size=16,  # E-step 预测批次大小
    em_run_name="em_finetune_run"
):
    print("\n" + "="*30)
    print("       Starting EM Fine-tuning Loop")
    print("="*30 + "\n")

    # 初始化 wandb (为整个 EM 流程创建一个新的 run)
    wandb.init(project="qwen2.5-sentence-equivalence-em", name=em_run_name, config={
        "em_iterations": em_iterations,
        "e_step_threshold": e_step_threshold,
        "initial_config": initial_training_config
    })

    current_model_dir = initial_model_dir
    tokenizer_dir = initial_model_dir # 分词器通常不变

    # --- 加载完整的、未经预处理的原始数据集 ---
    # 注意：我们每次 E-step 都需要原始的 Sentence1/Sentence2 文本
    original_dataset = load_data(train_path, test_path, validation_path)
    original_train_dataset = original_dataset['train']
    original_eval_dataset = original_dataset['validation']
    original_test_dataset = original_dataset['test'] # 用于最终评估的原始文本

    # --- 加载验证集和测试集 (预处理一次即可) ---
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    preprocess_with_tokenizer = partial(preprocess_function, tokenizer=tokenizer, max_length=2080)

    # 预处理验证集和测试集 (只需要做一次)
    remove_cols_eval = [col for col in original_eval_dataset.column_names if col not in ['input_ids', 'attention_mask', 'labels']]
    encoded_eval_dataset = original_eval_dataset.map(preprocess_with_tokenizer, batched=True, remove_columns=remove_cols_eval)

    remove_cols_test = [col for col in original_test_dataset.column_names if col not in ['input_ids', 'attention_mask', 'labels']]
    encoded_test_dataset = original_test_dataset.map(preprocess_with_tokenizer, batched=True, remove_columns=remove_cols_test)


    # --- EM 循环 ---
    for i in range(1, em_iterations + 1):
        print(f"\n===== EM Iteration {i}/{em_iterations} =====")

        # --- E-step ---
        print(f"--- Loading model for E-step from: {current_model_dir} ---")
        model = AutoModelForCausalLM.from_pretrained(
            current_model_dir,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto",
            max_memory={i: "18GiB" for i in range(torch.cuda.device_count())}, # 根据需要调整
        )
        if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
             model.config.pad_token_id = tokenizer.pad_token_id
        # 调整 embedding size (如果需要)
        model.resize_token_embeddings(len(tokenizer))


        cleaned_train_dataset = clean_data_e_step(
            model=model,
            tokenizer=tokenizer,
            original_train_dataset=original_train_dataset, # 使用原始文本数据集
            threshold=e_step_threshold,
            batch_size=e_step_batch_size
        )

        # 释放 E-step 模型占用的显存
        del model
        gc.collect()
        torch.cuda.empty_cache()

        if len(cleaned_train_dataset) == 0:
             print("Error: Cleaned training dataset is empty. Stopping EM iterations.")
             break

        # --- M-step ---
        # current_model_dir 在 M-step 内部加载
        next_model_dir = m_step_finetune(
            model_path=current_model_dir, # 从上一轮的模型开始训练
            tokenizer_path=tokenizer_dir,
            train_dataset=cleaned_train_dataset, # 使用清理后的数据
            eval_dataset=encoded_eval_dataset, # 使用预处理好的验证集
            test_dataset=encoded_test_dataset, # 使用预处理好的测试集
            em_iter=i,
            training_config=initial_training_config, # 使用固定的训练超参
            base_output_dir=em_output_base_dir,
            base_model_dir=em_model_base_dir
        )
        current_model_dir = next_model_dir # 更新模型路径

    print("\n" + "="*30)
    print("       EM Fine-tuning Loop Finished")
    print(f"       Final model saved in: {current_model_dir}")
    print("="*30 + "\n")

    wandb.finish()
    return current_model_dir

# ============================================================
#                         Main Execution
# ============================================================

if __name__ == "__main__":
    # --- Step 1: Initial Training / Hyperparameter Sweep (可选) ---
    # 如果已经有训练好的模型和最佳配置，可以跳过此步骤
    run_initial_sweep = False # 设置为 True 来运行 sweep
    best_initial_model_dir = initial_model_save_dir # 或者指定已有的最佳模型路径
    # 需要定义或加载最佳超参数配置
    best_hyperparams = {
         'learning_rate': 2.5e-5, # 示例：假设这是找到的最佳LR
         'per_device_train_batch_size': 4,
         'num_train_epochs': 3, # 初始训练的 epochs
         'weight_decay': 0.01,
         'gradient_accumulation_steps': 4,
         'lr_scheduler_type': "cosine",
         'warmup_ratio': 0.0
    }

    if run_initial_sweep:
        print("--- Starting Hyperparameter Sweep ---")
        sweep_id = wandb.sweep(sweep_config, project="qwen2.5-finetuneHyperparams-3090sentence-equivalence-sweep-direct-label")
        # 注意：wandb.agent 会多次调用 initial_train。我们需要获取最佳运行的配置和模型路径。
        # 这通常需要查询 wandb API 或手动记录最佳运行的 ID 和配置。
        # 为简化，这里假设 sweep 后我们手动设置了 best_initial_model_dir 和 best_hyperparams
        # wandb.agent(sweep_id, function=lambda: initial_train(run_name=f"sweep_run_{random.randint(1000,9999)}"), count=sweep_config['max_trials'])
        print("Sweep finished. Please manually set 'best_initial_model_dir' and 'best_hyperparams' based on sweep results.")
        # exit() # 通常在 sweep 后停止，检查结果再进行 EM
    else:
        # 或者直接进行一次初始训练（如果需要的话）
        # best_initial_model_dir, best_hyperparams = initial_train(config=best_hyperparams, run_name="initial_single_train")
        print(f"Skipping initial training/sweep. Using existing model at: {best_initial_model_dir}")
        print(f"Using hyperparameters: {best_hyperparams}")


    # --- Step 2: Run EM Fine-tuning ---
    # 确保初始模型路径和配置是正确的
    if not os.path.exists(best_initial_model_dir):
         print(f"Error: Initial model directory not found: {best_initial_model_dir}")
    else:
         em_iterations = 3 # 设置 EM 迭代次数
         e_step_threshold = 0.95 # 设置 E-step 概率阈值
         e_step_batch_size = 32 # E-step batch size (根据显存调整)

         final_model_dir = run_em_finetuning(
             initial_model_dir=best_initial_model_dir,
             initial_training_config=best_hyperparams,
             train_path='data/traindata_with_result.json',
             test_path='data/testdata_with_result.json',
             validation_path='data/validationdata_with_result_500.json',
             em_iterations=em_iterations,
             e_step_threshold=e_step_threshold,
             e_step_batch_size=e_step_batch_size,
             em_run_name=f"em_iters_{em_iterations}_thresh_{e_step_threshold}"
         )
         print(f"\nEM fine-tuning complete. Final model is saved in: {final_model_dir}")

         # --- Step 3: Final Evaluation of the EM model (可选) ---
         print("\n--- Evaluating the final EM model ---")
         # 加载最终模型和分词器
         final_tokenizer = AutoTokenizer.from_pretrained(final_model_dir, trust_remote_code=True)
         if final_tokenizer.pad_token is None: final_tokenizer.pad_token = final_tokenizer.eos_token
         final_model = AutoModelForCausalLM.from_pretrained(
             final_model_dir,
             trust_remote_code=True,
             torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
             device_map="auto",
             max_memory={i: "18GiB" for i in range(torch.cuda.device_count())},
         )
         if final_model.config.pad_token_id is None and final_tokenizer.pad_token_id is not None:
              final_model.config.pad_token_id = final_tokenizer.pad_token_id
         final_model.resize_token_embeddings(len(final_tokenizer))


         # 加载原始测试集并预处理
         original_dataset = load_data('data/traindata_with_result.json', 'data/testdata_with_result.json', 'data/validationdata_with_result_500.json')
         original_test_dataset = original_dataset['test']
         preprocess_final = partial(preprocess_function, tokenizer=final_tokenizer, max_length=2080)
         remove_cols_test = [col for col in original_test_dataset.column_names if col not in ['input_ids', 'attention_mask', 'labels']]
         final_encoded_test_dataset = original_test_dataset.map(preprocess_final, batched=True, remove_columns=remove_cols_test)


         # 使用 batch_evaluate 进行评估
         final_test_metrics = batch_evaluate(
             model=final_model,
             eval_dataset=final_encoded_test_dataset,
             tokenizer=final_tokenizer,
             batch_size=4 # 评估 batch size
         )
         print("\nFinal EM Model Test Set Performance:")
         for metric, value in final_test_metrics.items():
             print(f"Test {metric}: {value:.4f}")

         # (可选) 将最终结果记录到 wandb
         if wandb.run: # 如果 wandb run 还在活动
             wandb.summary.update({
                 "final_em_test_accuracy": final_test_metrics.get('accuracy', 0),
                 "final_em_test_precision": final_test_metrics.get('precision', 0),
                 "final_em_test_recall": final_test_metrics.get('recall', 0),
                 "final_em_test_f1": final_test_metrics.get('f1', 0),
             })
             wandb.finish() # 确保关闭 run