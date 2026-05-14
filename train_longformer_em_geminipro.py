import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from transformers.models.longformer import LongformerTokenizer, LongformerForSequenceClassification
from datasets import load_dataset, Dataset
import evaluate
import wandb
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import random
# import nltk # No longer needed for splitting
import os
from tqdm.auto import tqdm
import copy
import re # For word counting
os.environ["CUDA_VISIBLE_DEVICES"] = "2" # 根据你的GPU设置

# --- Configuration ---
# Set the path to your fine-tuned checkpoint
INITIAL_CHECKPOINT_PATH = 'results/longformer_results/checkpoint-24265'
# Set the batch size for E-step processing
E_STEP_BATCH_SIZE = 32 # Adjust based on GPU memory
# --- 添加一个配置常量 ---
MAX_SUBPAIRS_PER_EXAMPLE = 150 # 限制每个原始样本最多生成多少子句对用于预测，需要调整
# --- 新增：E-step缓存配置 ---
CACHE_FIRST_E_STEP = True  # 是否启用缓存
CACHED_E_STEP_PATH = 'dataset/cached_first_e_step.arrow'  # 缓存文件路径

# --- 固定随机种子 ---
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
# --- End 固定随机种子 ---

# --- wandb Sweep 配置 (Adjusted for no initial training hyperparams) ---
sweep_config = {
    'method': 'bayes',
    'metric': {
        'name': 'final_eval/f1', # Monitor final test set F1
        'goal': 'maximize'
    },
    'parameters': {
        # Hyperparameters for M-step fine-tuning
        'learning_rate': { # Learning rate for M-steps
            'min': 5e-7, # Often use smaller LR for further tuning
            'max': 2e-5
        },
        'per_device_train_batch_size': { # Batch size for M-steps
            'values': [4]
        },
        'weight_decay': { # Weight decay for M-steps
            'min': 0.0,
            'max': 0.1
        },
        # --- EM 算法超参数 ---
        'num_em_iterations': {
            'values': [1, 2] # EM迭代次数
        },
        'confidence_threshold': {
            'values': [0.95] # 移除子句对的置信度阈值
        },
        'lr_scheduler_type': {
            'values': ["cosine"]
        },
        'm_step_num_train_epochs': { # M-step微调轮数
             'values': [1]
        }
        # --- End EM 算法超参数 ---
    },
    'max_trials': 10, # 可根据需要调整
}

sweep_id = wandb.sweep(sweep_config, project="longformer-em-gemini-sentence-equivalence-sweep-v2")
# --- End wandb Sweep 配置 ---


# --- 数据加载 (保持不变) ---
def load_data(train_path, test_path, validation_path):
    dataset = load_dataset('json', data_files={
        'train': train_path,
        'test': test_path,
        'validation': validation_path
    })
    return dataset
# --- End 数据加载 ---

# --- 数据预处理 (保持不变) ---
def preprocess_function(examples, tokenizer):
    return tokenizer(examples['Sentence1'], examples['Sentence2'], truncation='longest_first', padding='max_length', max_length=2048)
# --- End 数据预处理 ---

# --- 评估指标 (保持不变) ---
accuracy_metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    logits_tensor = torch.tensor(logits).float()
    probabilities = torch.softmax(logits_tensor, dim=-1)[:, 1].numpy()

    try:
        accuracy = accuracy_metric.compute(predictions=predictions, references=labels)['accuracy']
    except Exception as e:
        accuracy = -1
    try:
        precision = precision_score(labels, predictions, average='binary', zero_division=0)
    except Exception as e:
        precision = -1
    try:
        recall = recall_score(labels, predictions, average='binary', zero_division=0)
    except Exception as e:
        recall = -1
    try:
        f1 = f1_score(labels, predictions, average='binary', zero_division=0)
    except Exception as e:
        f1 = -1
    try:
        if len(np.unique(labels)) > 1:
             roc_auc = roc_auc_score(labels, probabilities)
        else:
             roc_auc = -1
    except Exception as e:
        roc_auc = -1

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }
# --- End 评估指标 ---


# === EM 算法相关函数 (Modified) ===

def split_by_period(text):
    """使用句号'.'分割文本，并过滤空字符串"""
    if not isinstance(text, str):
        return []
    # Split by '.' and remove leading/trailing whitespace from each part
    parts = [part.strip() for part in text.split('.')]
    # Filter out empty strings that might result from ".." or leading/trailing '.'
    return [part for part in parts if part]

def count_words(text):
    """计算文本中的单词数（按空格分割）"""
    if not isinstance(text, str):
        return 0
    # Simple space-based word count
    return len(text.split())

def process_batch_e_step(batch, model, tokenizer, threshold, device):
    """
    处理一批样本以进行E-step修改（优化版：批处理预测）。
    仅预测两个子句都>3个词的子句对，但移除时仍移除原始句号分割的子句。
    """
    batch_size = len(batch['Sentence1'])
    all_sub_pairs_s1_predict = [] # Sub-pairs to send to model (s1 > 3 words, s2 > 3 words)
    all_sub_pairs_s2_predict = []
    # Map: predict_pair_index -> (batch_idx, s1_orig_idx, s2_orig_idx) for the pair sent to model
    sub_pair_predict_mapping = []
    # Store original sentences split by period for reconstruction
    original_splits_s1 = [split_by_period(s1) for s1 in batch['Sentence1']]
    original_splits_s2 = [split_by_period(s2) for s2 in batch['Sentence2']]
    # Track results per example in the batch - start with copies of originals
    results = {
        'Sentence1': batch['Sentence1'][:],
        'Sentence2': batch['Sentence2'][:],
        'modified_in_em': [False] * batch_size,
        # Preserve other columns from the input batch
        **{k: v for k, v in batch.items() if k not in ['Sentence1', 'Sentence2', 'modified_in_em']}
    }
    # Store max prob (> threshold) found for each example from *valid predicted pairs*
    max_probs_per_example = [-1.0] * batch_size
    # Store the *original indices* (s1_idx, s2_idx) corresponding to the best pair found
    indices_to_remove_per_example = [None] * batch_size

    # 1. Iterate through batch, identify multi-sentence pairs, collect sub-pairs eligible for prediction
    current_predict_pair_index = 0
    for i in range(batch_size):
        sents1 = original_splits_s1[i]
        sents2 = original_splits_s2[i]
        is_multi = len(sents1) > 1 or len(sents2) > 1

        if not is_multi or not sents1 or not sents2:
            continue # Skip single-sentence examples

        # 只配对同一索引的s1和s2
        min_length = min(len(sents1), len(sents2))
        for idx in range(min_length):
            s1 = sents1[idx]
            s2 = sents2[idx]
            # Check word count condition FOR PREDICTION ONLY
            if count_words(s1) > 3 and count_words(s2) > 3:
                all_sub_pairs_s1_predict.append(s1)
                all_sub_pairs_s2_predict.append(s2)
                # Store mapping: index in prediction batch -> (original batch index, original s1 index, original s2 index)
                sub_pair_predict_mapping.append((i, idx, idx))
                current_predict_pair_index += 1

        # for s1_idx, s1 in enumerate(sents1):
        #     for s2_idx, s2 in enumerate(sents2):
        #         # Check word count condition FOR PREDICTION ONLY
        #         if count_words(s1) > 3 and count_words(s2) > 3:
        #             all_sub_pairs_s1_predict.append(s1)
        #             all_sub_pairs_s2_predict.append(s2)
        #             # Store mapping: index in prediction batch -> (original batch index, original s1 index, original s2 index)
        #             sub_pair_predict_mapping.append((i, s1_idx, s2_idx))
        #             current_predict_pair_index += 1

    # 2. Perform batch prediction if any valid sub-pairs were collected
    if all_sub_pairs_s1_predict:
        probabilities = []
        try:
            inputs = tokenizer(all_sub_pairs_s1_predict, all_sub_pairs_s2_predict, return_tensors='pt', padding=True, truncation='longest_first', max_length=tokenizer.model_max_length) # Adjust max_length if needed
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                probabilities = torch.softmax(outputs.logits.float(), dim=-1)[:, 1] # Prob of class '1'

            # 3. Distribute probabilities back and find the best pair *above threshold* for each original example
            for pred_idx, prob_tensor in enumerate(probabilities):
                prob = prob_tensor.item()
                batch_idx, s1_orig_idx, s2_orig_idx = sub_pair_predict_mapping[pred_idx]

                # Check if this probability is the highest found *so far* for this example AND above the threshold
                if prob > threshold and prob > max_probs_per_example[batch_idx]:
                     max_probs_per_example[batch_idx] = prob
                     # Store the *original indices* of the sub-sentences that yielded this best probability
                     indices_to_remove_per_example[batch_idx] = (s1_orig_idx, s2_orig_idx)

        except Exception as e:
            print(f"Error during BATCH sub-pair prediction: {e}. Skipping modifications for this batch.")
            # Clear any potential partial results if prediction failed mid-way
            indices_to_remove_per_example = [None] * batch_size


    # 4. Reconstruct sentences for examples marked for modification based on the stored indices
    for i in range(batch_size):
        if indices_to_remove_per_example[i] is not None:
            s1_remove_idx, s2_remove_idx = indices_to_remove_per_example[i]
            original_s1_list = original_splits_s1[i] # Get the original split list
            original_s2_list = original_splits_s2[i]

            # Create new lists by excluding the sub-sentence at the stored index
            # These indices refer to the list obtained from split_by_period
            new_sents1 = [s for idx, s in enumerate(original_s1_list) if idx != s1_remove_idx]
            new_sents2 = [s for idx, s in enumerate(original_s2_list) if idx != s2_remove_idx]

            # Update example only if sentences remain after removal
            if sum(count_words(s) for s in new_sents1) > 6 and sum(count_words(s) for s in new_sents2) > 6:
                # Rejoin the REMAINING parts using '.' as separator
                results['Sentence1'][i] = ".".join(new_sents1) # No need to filter empty here as split_by_period already did
                results['Sentence2'][i] = ".".join(new_sents2)
                results['modified_in_em'][i] = True
                # print(f"Batch Mod Eg {i}: Removed pair originating from indices ({s1_remove_idx}, {s2_remove_idx})") # Debug

    # Return the modified batch dictionary (ensure all original keys are present)
    return results


def perform_e_step(original_dataset, model, tokenizer, threshold, device, batch_size):
    """执行E-step，返回修改后的数据集 (使用批处理)"""
    print("--- Starting E-step (Batched) ---")
    model.eval() # 设置模型为评估模式

    # 使用 map 处理数据集中的每个样本
    # fn_kwargs 将额外参数传递给 process_batch_e_step
    modified_dataset = original_dataset.map(
        process_batch_e_step,
        fn_kwargs={'model': model, 'tokenizer': tokenizer, 'threshold': threshold, 'device': device},
        batched=True,
        batch_size=batch_size, # 控制批处理大小
        desc="Running E-step processing (Batched)"
    )

    # 统计修改了多少样本
    try:
        if 'modified_in_em' in modified_dataset.column_names and modified_dataset.features['modified_in_em'].dtype in ['bool', 'int64', 'int32']:
             num_modified = sum(modified_dataset['modified_in_em'])
             print(f"E-step completed. {num_modified} examples modified.")
             wandb.log({"em/num_modified": num_modified})
             modified_dataset = modified_dataset.remove_columns(['modified_in_em'])
        else:
            print("Warning: 'modified_in_em' column not found or has unexpected type after E-step map.")
    except Exception as e:
         print(f"Error calculating or logging num_modified: {e}")

    # 过滤掉可能因修改产生的空句子对
    initial_count = len(modified_dataset)
    modified_dataset = modified_dataset.filter(lambda x: x['Sentence1'].strip() and x['Sentence2'].strip())
    filtered_count = len(modified_dataset)
    if initial_count != filtered_count:
        print(f"Filtered out {initial_count - filtered_count} examples with empty sentences after E-step.")

    print("--- Finished E-step ---")
    return modified_dataset

# === End EM 算法相关函数 ===


# --- 训练函数 (Modified: No initial fine-tuning, load checkpoint) ---
def train():
    run = wandb.init()
    config = wandb.config

    # Get hyperparameters for M-steps and EM from sweep config
    learning_rate = config.learning_rate
    per_device_train_batch_size = config.per_device_train_batch_size
    weight_decay = config.weight_decay
    num_em_iterations = config.num_em_iterations
    confidence_threshold = config.confidence_threshold
    m_step_num_train_epochs = config.m_step_num_train_epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载分词器
    # Assuming the checkpoint and base model use the same tokenizer architecture
    # If unsure, load tokenizer from the initial checkpoint's directory if it exists,
    # otherwise from the base model name.
    try:
        tokenizer = LongformerTokenizer.from_pretrained(INITIAL_CHECKPOINT_PATH)
        print(f"Loaded tokenizer from {INITIAL_CHECKPOINT_PATH}")
    except OSError:
        print(f"Warning: Tokenizer not found at {INITIAL_CHECKPOINT_PATH}. Loading from 'allenai/longformer-base-4096'.")
        tokenizer = LongformerTokenizer.from_pretrained('allenai/longformer-base-4096')


    # 加载原始数据集
    train_path = 'data/traindata_with_result.json'
    test_path = 'data/testdata_with_result.json'
    validation_path = 'data/validationdata_with_result_500.json'
    original_dataset = load_data(train_path, test_path, validation_path)

    # 预处理验证集和测试集 (只需要做一次)
    encoded_validation_dataset = original_dataset['validation'].map(lambda x: preprocess_function(x, tokenizer), batched=True)
    encoded_test_dataset = original_dataset['test'].map(lambda x: preprocess_function(x, tokenizer), batched=True)

    # --- EM 循环 ---
    current_model_path = INITIAL_CHECKPOINT_PATH
    current_train_dataset_original = original_dataset['train']

    print(f"Starting EM process from checkpoint: {current_model_path}")

    for em_iteration in range(num_em_iterations):
        step = em_iteration + 1
        print(f"\n--- Starting EM Iteration {step}/{num_em_iterations} ---")

        # --- E-step ---
        # 检查是否为第一次迭代且能使用缓存
        use_cached_dataset = (step == 1 and CACHE_FIRST_E_STEP and 
                             os.path.exists(CACHED_E_STEP_PATH) and
                             current_model_path == INITIAL_CHECKPOINT_PATH)
        
        if use_cached_dataset:
            print(f"--- Loading cached E-step results from {CACHED_E_STEP_PATH} ---")
            try:
                # 从缓存加载已处理的数据集
                modified_train_dataset_original = Dataset.load_from_disk(CACHED_E_STEP_PATH)
                print(f"Successfully loaded cached dataset with {len(modified_train_dataset_original)} examples")
                wandb.log({"em/used_cached_dataset": True})
            except Exception as e:
                print(f"Error loading cached dataset: {e}. Will perform E-step instead.")
                use_cached_dataset = False
        
        if not use_cached_dataset:
            print(f"--- Loading model from: {current_model_path} for E-step ---")
            # 加载用于E-step的模型
            try:
                model_for_e_step = LongformerForSequenceClassification.from_pretrained(current_model_path)
                model_for_e_step.to(device)
            except Exception as e:
                print(f"FATAL: Failed to load model from {current_model_path} for E-step {step}. Error: {e}")
                run.finish(exit_code=1)
                return

            # 执行E-step
            modified_train_dataset_original = perform_e_step(
                current_train_dataset_original,
                model_for_e_step,
                tokenizer,
                confidence_threshold,
                device,
                batch_size=E_STEP_BATCH_SIZE
            )
            
            # 如果是第一次迭代且使用的是初始模型，保存结果以便复用
            if step == 1 and CACHE_FIRST_E_STEP and current_model_path == INITIAL_CHECKPOINT_PATH:
                try:
                    print(f"--- Saving E-step results to {CACHED_E_STEP_PATH} for future runs ---")
                    # 创建缓存目录（如果不存在）
                    os.makedirs(os.path.dirname(CACHED_E_STEP_PATH), exist_ok=True)
                    modified_train_dataset_original.save_to_disk(CACHED_E_STEP_PATH)
                    print(f"Successfully cached E-step results ({len(modified_train_dataset_original)} examples)")
                    wandb.log({"em/cached_dataset_created": True})
                except Exception as e:
                    print(f"Error saving dataset to cache: {e}")
            
            # 释放E-step模型的内存
            del model_for_e_step
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 对修改后的数据集进行预处理
        encoded_modified_train_dataset = modified_train_dataset_original.map(
            lambda x: preprocess_function(x, tokenizer), 
            batched=True
        ).shuffle(seed=seed + step)

        # --- M-step ---
        print(f"--- Starting M-step {step} (Fine-tuning) ---")
        # 加载上一步训练得到的最佳模型 (or the initial checkpoint for step 1) 作为起点
        try:
            model_for_m_step = LongformerForSequenceClassification.from_pretrained(current_model_path)
            model_for_m_step.to(device)
        except Exception as e:
             print(f"FATAL: Failed to load model from {current_model_path} for M-step {step}. Error: {e}")
             run.finish(exit_code=1)
             return

        training_args_m_step = TrainingArguments(
            output_dir=f'./results/longformer_em_step{step}_{run.id}',
            eval_strategy="steps",
            eval_steps=2000, # Can adjust frequency
            learning_rate=learning_rate, # From sweep config
            per_device_train_batch_size=per_device_train_batch_size, # From sweep config
            per_device_eval_batch_size=per_device_train_batch_size * 2,
            num_train_epochs=m_step_num_train_epochs, # From sweep config
            weight_decay=weight_decay, # From sweep config
            logging_dir=f'./logs/longformer_em_step{step}_{run.id}',
            logging_steps=500,
            report_to="wandb",
            save_strategy="steps",
            save_steps=2000, # Can adjust frequency
            load_best_model_at_end=True,
            metric_for_best_model="f1", # Based on validation F1
            greater_is_better=True,
            save_total_limit=1 # Keep only the best checkpoint from this step
        )

        trainer_m_step = Trainer(
            model=model_for_m_step,
            args=training_args_m_step,
            train_dataset=encoded_modified_train_dataset, # Use modified dataset
            eval_dataset=encoded_validation_dataset,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics,
        )

        trainer_m_step.train()

        # Update the path to the best model from this M-step
        # The best checkpoint path is typically within the output_dir,
        # but save_model saves it cleanly. Let's save explicitly.
        m_step_best_model_path = f'./final_model_step{step}_{run.id}'
        trainer_m_step.save_model(m_step_best_model_path)
        current_model_path = m_step_best_model_path # Use this for the next iteration's E-step
        print(f"M-step {step} best model saved to {current_model_path}")

        # 评估并记录 M-step 后的模型性能
        eval_results_val_m_step = trainer_m_step.evaluate(encoded_validation_dataset)
        print(f"Validation Results (Step {step}):", eval_results_val_m_step)
        wandb.log({
            "em_step": step,
            "eval/loss": eval_results_val_m_step.get('eval_loss', -1), # Use .get for safety
            "eval/f1": eval_results_val_m_step.get('eval_f1', -1),
            "eval/accuracy": eval_results_val_m_step.get('eval_accuracy', -1),
            "eval/precision": eval_results_val_m_step.get('eval_precision', -1),
            "eval/recall": eval_results_val_m_step.get('eval_recall', -1),
            "eval/roc_auc": eval_results_val_m_step.get('eval_roc_auc', -1)
        })

        del model_for_m_step, trainer_m_step
        if torch.cuda.is_available():
             torch.cuda.empty_cache()

    # --- EM 循环结束 ---

    # --- 最终评估 ---
    print("\n--- Starting Final Evaluation ---")
    # 加载最后一次 EM 迭代产生的最佳模型
    try:
        print(f"Load final model from {current_model_path}.")
        final_model = LongformerForSequenceClassification.from_pretrained(current_model_path)
        final_model.to(device)
    except Exception as e:
         print(f"FATAL: Failed to load final model from {current_model_path}. Error: {e}")
         run.finish(exit_code=1)
         return

    final_training_args = TrainingArguments(
        output_dir=f'./results/final_evaluation_{run.id}',
        per_device_eval_batch_size=per_device_train_batch_size * 2,
        report_to="wandb"
    )
    final_trainer = Trainer(
        model=final_model,
        args=final_training_args,
        eval_dataset=encoded_test_dataset, # Evaluate on test set
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    final_eval_results_test = final_trainer.evaluate()
    print("\nFinal Test Results:", final_eval_results_test)

    # Log final test results to wandb
    wandb.log({
        "final_test/accuracy": final_eval_results_test.get('eval_accuracy', -1),
        "final_test/precision": final_eval_results_test.get('eval_precision', -1),
        "final_test/recall": final_eval_results_test.get('eval_recall', -1),
        "final_test/f1": final_eval_results_test.get('eval_f1', -1),
        "final_test/roc_auc": final_eval_results_test.get('eval_roc_auc', -1),
        "final_test/loss": final_eval_results_test.get('eval_loss', -1),
    })

    print("--- Training and EM process finished ---")
    run.finish() # Ensure W&B run finishes

# --- End 训练函数 ---

# --- 启动 Sweep Agent ---
# Ensure the specified checkpoint path exists before starting the agent
if not os.path.isdir(INITIAL_CHECKPOINT_PATH):
     print(f"Error: Initial checkpoint path not found: {INITIAL_CHECKPOINT_PATH}")
     print("Please ensure the checkpoint exists before running the sweep.")
else:
    print(f"Starting Wandb sweep {sweep_id}. Will load initial model from {INITIAL_CHECKPOINT_PATH}.")
    wandb.agent(sweep_id, function=train, count=sweep_config['max_trials'])
    print("Sweep finished.")