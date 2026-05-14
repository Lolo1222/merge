import torch
# Import DataParallel
from torch.nn import DataParallel
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from transformers.models.longformer import LongformerTokenizer, LongformerForSequenceClassification
from datasets import load_dataset, Dataset
import evaluate
import wandb
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import random
import os
from tqdm.auto import tqdm
import copy
import re

# --- Configuration ---
INITIAL_CHECKPOINT_PATH = 'results/longformer_results/checkpoint-24265'
E_STEP_BATCH_SIZE = 16 # Increased batch size maybe beneficial for multi-GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "6,7" # 根据你的GPU设置

# --- 固定随机种子 ---
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
# --- End 固定随机种子 ---

# --- wandb Sweep 配置 (保持不变) ---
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
            'values': [0.9, 0.95, 0.98] # 移除子句对的置信度阈值
        },
        'm_step_num_train_epochs': { # M-step微调轮数
             'values': [1, 2]
        }
        # --- End EM 算法超参数 ---
    },
    'max_trials': 10, # 可根据需要调整
}
sweep_id = wandb.sweep(sweep_config, project="longformer-em-sentence-equivalence-sweep-v3-multigpu")
# --- End wandb Sweep 配置 ---

# --- 数据加载, 预处理, 评估指标 (保持不变) ---
def load_data(train_path, test_path, validation_path):
    # ... (保持不变) ...
    dataset = load_dataset('json', data_files={
        'train': train_path,
        'test': test_path,
        'validation': validation_path
    })
    return dataset

def preprocess_function(examples, tokenizer):
    # ... (保持不变) ...
    return tokenizer(examples['Sentence1'], examples['Sentence2'], truncation='longest_first', padding='max_length', max_length=2048)

accuracy_metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    # ... (保持不变) ...
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    logits_tensor = torch.tensor(logits).float()
    probabilities = torch.softmax(logits_tensor, dim=-1)[:, 1].numpy()
    try: accuracy = accuracy_metric.compute(predictions=predictions, references=labels)['accuracy']
    except Exception: accuracy = -1
    try: precision = precision_score(labels, predictions, average='binary', zero_division=0)
    except Exception: precision = -1
    try: recall = recall_score(labels, predictions, average='binary', zero_division=0)
    except Exception: recall = -1
    try: f1 = f1_score(labels, predictions, average='binary', zero_division=0)
    except Exception: f1 = -1
    try:
        if len(np.unique(labels)) > 1: roc_auc = roc_auc_score(labels, probabilities)
        else: roc_auc = -1
    except Exception: roc_auc = -1
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1, 'roc_auc': roc_auc}
# --- End 数据加载, 预处理, 评估指标 ---

# === EM 算法相关函数 (Modified `perform_e_step`) ===

def split_by_period(text):
    # ... (保持不变) ...
    if not isinstance(text, str): return []
    parts = [part.strip() for part in text.split('.')]
    return [part for part in parts if part]

def count_words(text):
     # ... (保持不变) ...
    if not isinstance(text, str): return 0
    return len(text.split())

# process_batch_e_step remains the same as the previous version
def process_batch_e_step(batch, model, tokenizer, threshold, device):
    """
    处理一批样本以进行E-step修改（优化版：批处理预测）。
    仅预测两个子句都>3个词的子句对，但移除时仍移除原始句号分割的子句。
    模型可能是原始模型或DataParallel包装后的模型。
    """
    # <<<--- Start: process_batch_e_step (No changes needed here for DP) --- >>>
    batch_size = len(batch['Sentence1'])
    all_sub_pairs_s1_predict = [] # Sub-pairs to send to model (s1 > 3 words, s2 > 3 words)
    all_sub_pairs_s2_predict = []
    sub_pair_predict_mapping = [] # Map: predict_pair_index -> (batch_idx, s1_orig_idx, s2_orig_idx)
    original_splits_s1 = [split_by_period(s1) for s1 in batch['Sentence1']]
    original_splits_s2 = [split_by_period(s2) for s2 in batch['Sentence2']]
    results = {
        'Sentence1': batch['Sentence1'][:],
        'Sentence2': batch['Sentence2'][:],
        'modified_in_em': [False] * batch_size,
         **{k: v for k, v in batch.items() if k not in ['Sentence1', 'Sentence2', 'modified_in_em']}
    }
    max_probs_per_example = [-1.0] * batch_size
    indices_to_remove_per_example = [None] * batch_size

    # 1. Collect valid sub-pairs for prediction
    current_predict_pair_index = 0
    for i in range(batch_size):
        sents1 = original_splits_s1[i]
        sents2 = original_splits_s2[i]
        is_multi = len(sents1) > 1 or len(sents2) > 1
        if not is_multi or not sents1 or not sents2: continue

        for s1_idx, s1 in enumerate(sents1):
            for s2_idx, s2 in enumerate(sents2):
                if count_words(s1) > 3 and count_words(s2) > 3:
                    all_sub_pairs_s1_predict.append(s1)
                    all_sub_pairs_s2_predict.append(s2)
                    sub_pair_predict_mapping.append((i, s1_idx, s2_idx))
                    current_predict_pair_index += 1

    # 2. Perform batch prediction
    if all_sub_pairs_s1_predict:
        probabilities = []
        try:
            # Tokenize and move inputs to the *primary* device (e.g., cuda:0)
            # DataParallel expects inputs on the primary device before scattering
            primary_device = device if isinstance(device, torch.device) else torch.device(device)
            if primary_device.type == 'cuda':
                 primary_device = torch.device(f'cuda:{primary_device.index or 0}')

            inputs = tokenizer(all_sub_pairs_s1_predict, all_sub_pairs_s2_predict, return_tensors='pt', padding=True, truncation='longest_first', max_length=tokenizer.model_max_length)
            # Move inputs to the primary device for DP
            inputs = {k: v.to(primary_device) for k, v in inputs.items()}

            with torch.no_grad():
                # Pass inputs to the model (could be DP-wrapped)
                outputs = model(**inputs)
                # Gather results (DP does this automatically, logits are on primary device)
                probabilities = torch.softmax(outputs.logits.float(), dim=-1)[:, 1]

            # 3. Distribute probabilities back
            for pred_idx, prob_tensor in enumerate(probabilities):
                prob = prob_tensor.item()
                batch_idx, s1_orig_idx, s2_orig_idx = sub_pair_predict_mapping[pred_idx]
                if prob > threshold and prob > max_probs_per_example[batch_idx]:
                     max_probs_per_example[batch_idx] = prob
                     indices_to_remove_per_example[batch_idx] = (s1_orig_idx, s2_orig_idx)

        except Exception as e:
            print(f"Error during BATCH sub-pair prediction: {e}. Skipping modifications for this batch.")
            indices_to_remove_per_example = [None] * batch_size

    # 4. Reconstruct sentences
    for i in range(batch_size):
        if indices_to_remove_per_example[i] is not None:
            s1_remove_idx, s2_remove_idx = indices_to_remove_per_example[i]
            original_s1_list = original_splits_s1[i]
            original_s2_list = original_splits_s2[i]
            new_sents1 = [s for idx, s in enumerate(original_s1_list) if idx != s1_remove_idx]
            new_sents2 = [s for idx, s in enumerate(original_s2_list) if idx != s2_remove_idx]
            if new_sents1 and new_sents2:
                results['Sentence1'][i] = ".".join(new_sents1)
                results['Sentence2'][i] = ".".join(new_sents2)
                results['modified_in_em'][i] = True
    return results
    # <<<--- End: process_batch_e_step --- >>>


# Modified perform_e_step to use DataParallel
def perform_e_step(original_dataset, base_model, tokenizer, threshold, device, batch_size):
    """
    执行E-step，返回修改后的数据集。
    如果检测到多个GPU，则使用DataParallel包装模型进行推理。
    """
    print(f"--- Starting E-step (Batched, Batch Size: {batch_size}) ---")
    base_model.eval() # 设置基础模型为评估模式

    # Determine the model to use for processing: base model or DP-wrapped model
    model_to_process = base_model
    num_gpus = 0
    if device.type == 'cuda':
        num_gpus = torch.cuda.device_count()
        if num_gpus > 1:
            print(f"Using {num_gpus} GPUs for E-step inference via DataParallel.")
            # Wrap the model with DataParallel
            # Ensure the base_model is on the primary GPU (cuda:0) before wrapping
            primary_device = torch.device(f'cuda:{device.index or 0}')
            base_model.to(primary_device) # Move base model to primary GPU
            model_to_process = DataParallel(base_model) # Wrap it
            # Note: DP itself doesn't need .to(device) after wrapping if base is already there
        elif num_gpus == 1:
            print("Using 1 GPU for E-step inference.")
            # Ensure model is on the single GPU
            base_model.to(device)
            model_to_process = base_model
        else: # num_gpus == 0, device might be cuda but no devices found
             print("Warning: CUDA specified but no GPUs found. Using CPU for E-step.")
             device = torch.device('cpu') # Fallback to CPU
             base_model.to(device)
             model_to_process = base_model

    elif device.type == 'cpu':
        print("Using CPU for E-step inference.")
        base_model.to(device)
        model_to_process = base_model


    # 使用 map 处理数据集
    # 传递 base_model (给 DP 包装用) 或 DP 包装后的 model_to_process
    modified_dataset = original_dataset.map(
        process_batch_e_step,
        fn_kwargs={'model': model_to_process, # Pass the (potentially wrapped) model
                   'tokenizer': tokenizer,
                   'threshold': threshold,
                   'device': device}, # Pass the primary device
        batched=True,
        batch_size=batch_size,
        desc="Running E-step processing (Batched)"
    )

    # --- 统计和过滤 ---
    try:
        if 'modified_in_em' in modified_dataset.column_names:
             num_modified = sum(modified_dataset['modified_in_em'])
             print(f"E-step completed. {num_modified} examples modified.")
             wandb.log({"em/num_modified": num_modified})
             modified_dataset = modified_dataset.remove_columns(['modified_in_em'])
        else:
            print("Warning: 'modified_in_em' column not found after E-step map.")
    except Exception as e:
         print(f"Error calculating or logging num_modified: {e}")

    initial_count = len(modified_dataset)
    modified_dataset = modified_dataset.filter(lambda x: x['Sentence1'].strip() and x['Sentence2'].strip())
    filtered_count = len(modified_dataset)
    if initial_count != filtered_count:
        print(f"Filtered out {initial_count - filtered_count} examples with empty sentences after E-step.")
    # --- End 统计和过滤 ---

    # 重要: 如果使用了 DataParallel, model_to_process 是 DP 包装器。
    # 我们不需要显式地删除它，因为它是基于 base_model 的引用。
    # base_model 会在 train() 函数中被 del。

    print("--- Finished E-step ---")
    return modified_dataset

# === End EM 算法相关函数 ===


# --- 训练函数 (Modified: Load base model for E-step, Trainer uses base model) ---
def train():
    run = wandb.init()
    config = wandb.config
    learning_rate = config.learning_rate
    per_device_train_batch_size = config.per_device_train_batch_size
    weight_decay = config.weight_decay
    num_em_iterations = config.num_em_iterations
    confidence_threshold = config.confidence_threshold
    m_step_num_train_epochs = config.m_step_num_train_epochs

    # Determine primary device, handle potential index if specified e.g., "cuda:1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda' and device.index is None:
         device = torch.device('cuda:0') # Default to GPU 0 if multiple available
    print(f"Primary device determined as: {device}")


    # 加载分词器
    try:
        tokenizer = LongformerTokenizer.from_pretrained(INITIAL_CHECKPOINT_PATH)
        print(f"Loaded tokenizer from {INITIAL_CHECKPOINT_PATH}")
    except OSError:
        print(f"Warning: Tokenizer not found at {INITIAL_CHECKPOINT_PATH}. Loading from 'allenai/longformer-base-4096'.")
        tokenizer = LongformerTokenizer.from_pretrained('allenai/longformer-base-4096')

    # 加载原始数据集
    train_path = 'data/traindata_with_result.json'
    test_path = 'data/testdata_with_result.json'
    validation_path = 'data/validationdata_with_result.json'
    original_dataset = load_data(train_path, test_path, validation_path)

    # 预处理验证集和测试集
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
        print(f"--- Loading BASE model from: {current_model_path} for E-step ---")
        try:
            # Load the base (unwrapped) model. perform_e_step will handle wrapping.
            model_for_e_step_base = LongformerForSequenceClassification.from_pretrained(current_model_path)
            # Don't move to device yet, perform_e_step handles it based on DP usage
        except Exception as e:
            print(f"FATAL: Failed to load model from {current_model_path} for E-step {step}. Error: {e}")
            run.finish(exit_code=1); return

        # Perform E-step, passing the BASE model. It gets wrapped inside if needed.
        modified_train_dataset_original = perform_e_step(
            current_train_dataset_original,
            model_for_e_step_base, # Pass the base model
            tokenizer,
            confidence_threshold,
            device, # Pass the primary device
            batch_size=E_STEP_BATCH_SIZE
        )

        # 对修改后的数据集进行预处理
        encoded_modified_train_dataset = modified_train_dataset_original.map(lambda x: preprocess_function(x, tokenizer), batched=True).shuffle(seed=seed + step)

        # 释放 E-step 基础模型的显存 (DP wrapper is implicitly released)
        del model_for_e_step_base
        if torch.cuda.is_available(): torch.cuda.empty_cache()


        # --- M-step ---
        print(f"--- Starting M-step {step} (Fine-tuning) ---")
        try:
            # Load the UNWRAPPED model again for the Trainer
            model_for_m_step = LongformerForSequenceClassification.from_pretrained(current_model_path)
            # Trainer will handle device placement and its own parallelism (DP or DDP)
        except Exception as e:
             print(f"FATAL: Failed to load model from {current_model_path} for M-step {step}. Error: {e}")
             run.finish(exit_code=1); return

        training_args_m_step = TrainingArguments(
            output_dir=f'./results/longformer_em_step{step}_{run.id}',
            eval_strategy="steps", eval_steps=50,
            learning_rate=learning_rate,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_train_batch_size * 2,
            num_train_epochs=m_step_num_train_epochs,
            weight_decay=weight_decay,
            logging_dir=f'./logs/longformer_em_step{step}_{run.id}', logging_steps=25,
            report_to="wandb",
            save_strategy="steps", save_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="f1", greater_is_better=True,
            save_total_limit=1,
            # Let Trainer handle device placement based on environment/launch command
            # no_cuda=(device.type == 'cpu') # Explicitly tell trainer if CPU only
        )

        trainer_m_step = Trainer(
            model=model_for_m_step, # Pass UNWRAPPED model
            args=training_args_m_step,
            train_dataset=encoded_modified_train_dataset,
            eval_dataset=encoded_validation_dataset,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics,
        )

        trainer_m_step.train()

        # 保存 M-step 最佳模型 (Trainer saves the unwrapped model)
        m_step_best_model_path = f'./final_model_step{step}_{run.id}'
        trainer_m_step.save_model(m_step_best_model_path)
        current_model_path = m_step_best_model_path
        print(f"M-step {step} best model saved to {current_model_path}")

        # 评估并记录 M-step 验证结果
        eval_results_val_m_step = trainer_m_step.evaluate(encoded_validation_dataset)
        print(f"Validation Results (Step {step}):", eval_results_val_m_step)
        wandb.log({ "em_step": step, "eval/loss": eval_results_val_m_step.get('eval_loss', -1), "eval/f1": eval_results_val_m_step.get('eval_f1', -1), "eval/accuracy": eval_results_val_m_step.get('eval_accuracy', -1), "eval/precision": eval_results_val_m_step.get('eval_precision', -1), "eval/recall": eval_results_val_m_step.get('eval_recall', -1), "eval/roc_auc": eval_results_val_m_step.get('eval_roc_auc', -1) })

        del model_for_m_step, trainer_m_step
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # --- EM 循环结束 ---

    # --- 最终评估 ---
    print("\n--- Starting Final Evaluation ---")
    try:
        # Load the final UNWRAPPED model
        final_model = LongformerForSequenceClassification.from_pretrained(current_model_path)
        # No need to move to device manually if using Trainer for evaluation
    except Exception as e:
         print(f"FATAL: Failed to load final model from {current_model_path}. Error: {e}")
         run.finish(exit_code=1); return

    final_training_args = TrainingArguments(
        output_dir=f'./results/final_evaluation_{run.id}',
        per_device_eval_batch_size=per_device_train_batch_size * 2, # Can increase eval batch size
        report_to="none",
        # no_cuda=(device.type == 'cpu')
    )
    final_trainer = Trainer(
        model=final_model, # Pass unwrapped model
        args=final_training_args,
        eval_dataset=encoded_test_dataset, # Evaluate on test set
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    final_eval_results_test = final_trainer.evaluate()
    print("\nFinal Test Results:", final_eval_results_test)
    wandb.log({ "final_test/accuracy": final_eval_results_test.get('eval_accuracy', -1), "final_test/precision": final_eval_results_test.get('eval_precision', -1), "final_test/recall": final_eval_results_test.get('eval_recall', -1), "final_test/f1": final_eval_results_test.get('eval_f1', -1), "final_test/roc_auc": final_eval_results_test.get('eval_roc_auc', -1), "final_test/loss": final_eval_results_test.get('eval_loss', -1), })

    print("--- Training and EM process finished ---")
    run.finish()

# --- End 训练函数 ---

# --- 启动 Sweep Agent ---
if not os.path.isdir(INITIAL_CHECKPOINT_PATH):
     print(f"Error: Initial checkpoint path not found: {INITIAL_CHECKPOINT_PATH}")
     print("Please ensure the checkpoint exists before running the sweep.")
else:
    print(f"Starting Wandb sweep {sweep_id}. Will load initial model from {INITIAL_CHECKPOINT_PATH}.")
    # Note: This script itself is run as a single process.
    # DataParallel happens *within* perform_e_step on detected GPUs.
    # For M-step multi-GPU (like DDP), you'd typically launch this script
    # using `torchrun` or `accelerate launch`, and Trainer would detect it.
    # Running it directly `python your_script.py` will make Trainer use DP (if multi-GPU) or single GPU.
    wandb.agent(sweep_id, function=train, count=sweep_config['max_trials'])
    print("Sweep finished.")