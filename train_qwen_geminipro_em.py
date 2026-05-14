import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback # Import EarlyStopping
)
from datasets import load_dataset, Dataset # Import Dataset
import evaluate
import wandb
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import random
import os
from functools import partial
import shutil # For cleaning up checkpoints

# --- Constants and Setup ---
SEED = 42
MODEL_NAME = 'Qwen/Qwen2.5-0.5B-instruct'
TRAIN_PATH = 'data/traindata_with_result.json'
TEST_PATH = 'data/testdata_with_result.json'
VALIDATION_PATH = 'data/validationdata_with_result.json'
MAX_LENGTH = 512 # Max sequence length for tokenizer
CONFIDENCE_THRESHOLD = 0.8 # Threshold for E-step filtering (probability)

# Fixed Seed Function
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # Potentially add torch.backends.cudnn settings for full reproducibility if needed

set_seed(SEED)

# --- Directory Setup ---
base_output_dir = './em_results'
os.makedirs(base_output_dir, exist_ok=True)

# --- WandB Setup ---
# Initialize W&B only once in the main script if possible
# For simplicity here, we might initialize it in train, ensure project name is consistent
WANDB_PROJECT = "qwen2.5-em-sentence-equivalence"

# --- Load Data Function (same as before) ---
def load_data(train_path, test_path, validation_path):
    # ... (keep the previous load_data function)
    dataset = load_dataset('json', data_files={
        'train': train_path,
        'test': test_path,
        'validation': validation_path
    })
    return dataset

# --- Preprocessing Function (same as refined version before) ---
def preprocess_function(examples, tokenizer, max_length=512):
    # ... (keep the refined preprocess_function from the previous answer)
    sentences1 = examples['Sentence1']
    sentences2 = examples['Sentence2']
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

    # Get token IDs for '0' and '1' once
    token_id_0 = tokenizer.encode('0', add_special_tokens=False)[0]
    token_id_1 = tokenizer.encode('1', add_special_tokens=False)[0]

    for i in range(len(prompts)):
        prompt_ids = model_inputs['input_ids'][i]
        prompt_attention_mask = model_inputs['attention_mask'][i]

        # Ensure label_outputs['input_ids'][i] is not empty
        if not label_outputs['input_ids'][i]:
             print(f"Warning: Empty label output for example {i}, label_text: '{label_texts[i]}'. Skipping.")
             continue # Skip this problematic example

        label_ids = label_outputs['input_ids'][i]

        # Simple check: ensure label is '0' or '1' token id
        # This assumes '0' and '1' tokenize to single, predictable tokens
        if label_ids[0] not in [token_id_0, token_id_1]:
            print(f"Warning: Unexpected label token ID {label_ids[0]} for label text '{label_texts[i]}'. Assigning based on original int.")
            # Fallback based on original integer label if tokenization is weird
            label_ids = [token_id_1] if labels_int[i] == 1 else [token_id_0]


        input_ids = prompt_ids + label_ids
        attention_mask = prompt_attention_mask + [1] * len(label_ids)
        labels = [-100] * len(prompt_ids) + label_ids

        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            attention_mask = attention_mask[:max_length]
            labels = labels[:max_length]
            if all(l == -100 for l in labels):
                 # print(f"Warning: Example {i} truncated, losing all valid labels.") # Reduce verbosity
                 continue # Skip if all labels are lost

        final_input_ids.append(input_ids)
        final_attention_mask.append(attention_mask)
        final_labels.append(labels)

    # Important: Need to return original labels for E-step filtering if needed later
    # However, the map function usually removes columns. Let's handle filtering outside.
    return {
        'input_ids': final_input_ids,
        'attention_mask': final_attention_mask,
        'labels': final_labels,
    }


# --- Compute Metrics Function (same as refined version before) ---
accuracy_metric = evaluate.load("accuracy")
def compute_metrics(eval_pred, tokenizer):
    # ... (keep the refined compute_metrics function)
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = np.argmax(logits, axis=-1)

    predicted_labels_int = []
    true_labels_int = []

    token_id_0 = tokenizer.encode('0', add_special_tokens=False)[0]
    token_id_1 = tokenizer.encode('1', add_special_tokens=False)[0]

    for i in range(labels.shape[0]):
        label_indices = np.where(labels[i] != -100)[0]
        if len(label_indices) > 0:
            target_index = label_indices[0]

            predicted_token_id = predictions[i, target_index]
            true_token_id = labels[i, target_index]

            # Determine predicted label (0 or 1)
            if predicted_token_id == token_id_1:
                predicted_labels_int.append(1)
            elif predicted_token_id == token_id_0:
                predicted_labels_int.append(0)
            else:
                # If prediction is neither '0' nor '1' token, treat as incorrect (e.g., map to 0)
                predicted_labels_int.append(0)

            # Determine true label (0 or 1)
            if true_token_id == token_id_1:
                true_labels_int.append(1)
            elif true_token_id == token_id_0:
                true_labels_int.append(0)
            else:
                 # This case should ideally not happen if preprocessing is correct
                 # print(f"Warning: Unexpected true label token ID in compute_metrics: {true_token_id}")
                 # If it happens, skip this sample pair for metric calculation
                 if len(predicted_labels_int) == len(true_labels_int) + 1:
                     predicted_labels_int.pop()
                 continue

    if not true_labels_int or not predicted_labels_int or len(true_labels_int) != len(predicted_labels_int):
         # print("Warning: No valid labels found or length mismatch in compute_metrics.")
         return {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0, 'roc_auc': 0.5}

    accuracy = accuracy_metric.compute(predictions=predicted_labels_int, references=true_labels_int)['accuracy']
    try:
         precision = precision_score(true_labels_int, predicted_labels_int, average='binary', zero_division=0)
         recall = recall_score(true_labels_int, predicted_labels_int, average='binary', zero_division=0)
         f1 = f1_score(true_labels_int, predicted_labels_int, average='binary', zero_division=0)
         if len(set(true_labels_int)) > 1:
             roc_auc = roc_auc_score(true_labels_int, predicted_labels_int)
         else:
             roc_auc = 0.5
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

# --- Modified Training Function ---
def train_model(
    train_dataset: Dataset,
    eval_dataset: Dataset,
    model_checkpoint: str = MODEL_NAME, # Can be path or model name
    output_dir: str = "stage_output",
    num_train_epochs: int = 1,
    learning_rate: float = 2e-5,
    per_device_train_batch_size: int = 8,
    weight_decay: float = 0.01,
    lr_scheduler_type: str = "cosine",
    warmup_ratio: float = 0.0,
    gradient_accumulation_steps: int = 1,
    run_name: str = "train_stage"
):
    """Trains or fine-tunes the model on the provided datasets."""
    print(f"\n--- Starting Training Stage: {run_name} ---")
    print(f"Model Checkpoint: {model_checkpoint}")
    print(f"Output Directory: {output_dir}")
    print(f"Training on {len(train_dataset)} examples for {num_train_epochs} epochs.")

    # Initialize W&B Run for this stage
    run = wandb.init(project=WANDB_PROJECT, name=run_name, reinit=True, config={
        "learning_rate": learning_rate,
        "per_device_train_batch_size": per_device_train_batch_size,
        "num_train_epochs": num_train_epochs,
        "weight_decay": weight_decay,
        "lr_scheduler_type": lr_scheduler_type,
        "warmup_ratio": warmup_ratio,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "model_checkpoint": model_checkpoint,
        "train_dataset_size": len(train_dataset)
    })

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True) # Use consistent model name for tokenizer
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
            print("Set pad_token to eos_token")
        else:
            # Handle case where eos_token is also missing (unlikely for Qwen)
            raise ValueError("Tokenizer does not have an eos_token to use as pad_token.")

    model = AutoModelForCausalLM.from_pretrained(
        model_checkpoint, # Load from specified checkpoint or base model
        trust_remote_code=True,
        # torch_dtype=torch.bfloat16, # Optional: if supported and desired
        device_map='auto'
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    # Data Collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8
    )

    # Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch", # Save checkpoints every epoch
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_train_batch_size * 2,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        lr_scheduler_type=lr_scheduler_type,
        warmup_ratio=warmup_ratio,
        gradient_accumulation_steps=gradient_accumulation_steps,
        logging_dir=os.path.join(output_dir, 'logs'),
        logging_steps=100,
        report_to="wandb",
        load_best_model_at_end=True, # Load best model based on eval metric
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        save_total_limit=2, # Keep last 2 checkpoints + best one
        fp16=torch.cuda.is_available(),
        # bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        remove_unused_columns=False, # Keep columns needed by collator/compute_metrics
        label_names=["labels"], # Explicitly tell Trainer the label column name
    )

    # Trainer
    compute_metrics_with_tokenizer = partial(compute_metrics, tokenizer=tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_with_tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)] # Optional: Stop if no improvement
    )

    # Train
    trainer.train(resume_from_checkpoint=None) # Start fresh training for this stage or from scratch if model_checkpoint is base model

    # Evaluate final best model on validation set
    print("Evaluating best model on Validation Set...")
    eval_results = trainer.evaluate(eval_dataset=eval_dataset)
    print("Validation Results:", eval_results)

    # Save the best model explicitly (Trainer might already do this with load_best_model_at_end)
    best_model_path = os.path.join(output_dir, "best_model")
    print(f"Saving best model to {best_model_path}")
    trainer.save_model(best_model_path)
    tokenizer.save_pretrained(best_model_path)

    wandb.finish()
    return best_model_path # Return path to the best model of this stage

# --- E-Step Function ---
def run_e_step(
    model_checkpoint: str,
    original_train_dataset: Dataset, # The full, original training data
    tokenizer: AutoTokenizer,
    confidence_threshold: float = 0.8,
    batch_size: int = 16 # Batch size for inference
):
    """
    Runs the E-step: Predicts on non-equivalent training examples and
    filters out those confidently predicted as equivalent.

    Args:
        model_checkpoint: Path to the model trained in the previous step.
        original_train_dataset: The initial training dataset with original 'labels'.
        tokenizer: The tokenizer.
        confidence_threshold: Probability threshold to filter.
        batch_size: Batch size for E-step inference.

    Returns:
        Dataset: The filtered training dataset.
    """
    print(f"\n--- Running E-Step ---")
    print(f"Using model: {model_checkpoint}")
    print(f"Filtering threshold: {confidence_threshold}")

    # 1. Load Model for Inference
    model = AutoModelForCausalLM.from_pretrained(
        model_checkpoint,
        trust_remote_code=True,
        device_map='auto' # Use GPU for inference
    )
    model.eval() # Set model to evaluation mode

    # 2. Filter for 'non-equivalent' examples (label == 0)
    # Assumes original dataset has an integer 'labels' column before preprocessing
    non_equiv_dataset = original_train_dataset.filter(lambda x: x['labels'] == 0)
    print(f"Found {len(non_equiv_dataset)} non-equivalent examples in original training set.")

    if len(non_equiv_dataset) == 0:
        print("No non-equivalent examples to process in E-step.")
        return original_train_dataset # Return original if nothing to filter

    # 3. Preprocess these examples for inference
    # We need input_ids and attention_mask, labels are not strictly needed for predict
    preprocess_for_e = partial(preprocess_function, tokenizer=tokenizer, max_length=MAX_LENGTH)
    # Important: Keep original index to map back for filtering
    non_equiv_dataset_processed = non_equiv_dataset.map(
        preprocess_for_e,
        batched=True,
        remove_columns=non_equiv_dataset.column_names # Remove original columns
    )

    # 4. Run Inference using Trainer.predict
    # Need a dummy TrainingArguments for prediction Trainer
    predict_args = TrainingArguments(
        output_dir=os.path.join(base_output_dir, "e_step_predict_temp"),
        per_device_eval_batch_size=batch_size,
        remove_unused_columns=False,
        fp16=torch.cuda.is_available(),
        # bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    )
    data_collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100)

    # We need the `labels` column for the DataCollator, even though they are masked during loss calculation
    # Ensure the processed dataset still has 'labels' if needed by collator
    if 'labels' not in non_equiv_dataset_processed.column_names:
         raise ValueError("Processed dataset for E-step prediction is missing 'labels' column needed by DataCollator.")


    predictor = Trainer(
        model=model,
        args=predict_args,
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    print(f"Running prediction on {len(non_equiv_dataset_processed)} processed non-equivalent examples...")
    predictions = predictor.predict(non_equiv_dataset_processed)
    logits = predictions.predictions
    # labels_pred = predictions.label_ids # These are the input labels, not predictions

    # Cleanup temp dir
    # shutil.rmtree(os.path.join(base_output_dir, "e_step_predict_temp")) # Careful with parallel runs

    # 5. Analyze Predictions
    # Get token IDs for '0' and '1'
    token_id_0 = tokenizer.encode('0', add_special_tokens=False)[0]
    token_id_1 = tokenizer.encode('1', add_special_tokens=False)[0]

    # Get probabilities for the target token (first non -100 label position)
    probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1) # Use float32 for stability

    indices_to_remove = []
    original_indices = non_equiv_dataset['id'] # Assuming you have a unique 'id' or can get indices

    # Iterate through the processed dataset to find the target prediction index
    target_pred_indices = []
    input_labels = non_equiv_dataset_processed['labels']
    for i in range(len(input_labels)):
        label_indices = np.where(np.array(input_labels[i]) != -100)[0]
        if len(label_indices) > 0:
            target_pred_indices.append(label_indices[0])
        else:
            # This case means the label was completely truncated or missing
            target_pred_indices.append(None) # Mark as invalid


    print(f"Analyzing {len(probs)} predictions...")
    count_filtered = 0
    for i in range(len(probs)):
        target_idx = target_pred_indices[i]
        if target_idx is None:
            # print(f"Skipping analysis for example {i} due to missing target index.")
            continue # Skip if label was truncated

        # Check probability of predicting '1' at the target position
        prob_predict_1 = probs[i, target_idx, token_id_1].item()

        # If original label is 0, but model predicts 1 with high confidence
        if prob_predict_1 > confidence_threshold:
            # Get the original index/id from the non_equiv_dataset mapping
            original_example_index = original_indices[i] # Map back using the index or ID
            indices_to_remove.append(original_example_index)
            count_filtered += 1

    print(f"Identified {count_filtered} non-equivalent examples predicted as equivalent with prob > {confidence_threshold}.")

    # 6. Filter Original Dataset
    if not indices_to_remove:
        print("No examples to filter. Returning original dataset.")
        return original_train_dataset

    # Use a set for efficient lookup
    indices_to_remove_set = set(indices_to_remove)
    print(f"Filtering examples with original IDs/indices: {list(indices_to_remove_set)[:10]}...") # Print a few

    # Ensure the original dataset has unique IDs or use indices correctly
    if 'id' in original_train_dataset.column_names:
         filtered_dataset = original_train_dataset.filter(
             lambda example: example['id'] not in indices_to_remove_set
         )
    else:
         # If no ID, filter by index (requires dataset to be in original order)
         original_indices_all = list(range(len(original_train_dataset)))
         filtered_dataset = original_train_dataset.select(
             i for i in original_indices_all if i not in indices_to_remove_set
         )


    print(f"Original training size: {len(original_train_dataset)}")
    print(f"Filtered training size: {len(filtered_dataset)}")

    # Cleanup model from memory
    del model
    torch.cuda.empty_cache()

    return filtered_dataset


# --- Main Orchestration Script ---
if __name__ == "__main__":
    set_seed(SEED)

    # --- Load Original Data ---
    print("Loading original datasets...")
    original_datasets = load_data(TRAIN_PATH, TEST_PATH, VALIDATION_PATH)

    # --- Prepare Datasets (Initial Preprocessing) ---
    print("Preprocessing datasets...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Add unique ID if not present, needed for reliable filtering
    if 'id' not in original_datasets['train'].column_names:
        print("Adding unique 'id' column to datasets.")
        original_datasets = original_datasets.map(lambda example, idx: {'id': idx}, with_indices=True)


    preprocess_with_tokenizer = partial(preprocess_function, tokenizer=tokenizer, max_length=MAX_LENGTH)
    # Process val/test once
    eval_dataset_processed = original_datasets['validation'].map(
        preprocess_with_tokenizer, batched=True, remove_columns=original_datasets['validation'].column_names
    )
    test_dataset_processed = original_datasets['test'].map(
        preprocess_with_tokenizer, batched=True, remove_columns=original_datasets['test'].column_names
    )

    # --- Stage 1: Initial Training ---
    stage1_output_dir = os.path.join(base_output_dir, "stage1")
    # Preprocess initial training data
    train_dataset_s1_processed = original_datasets['train'].map(
        preprocess_with_tokenizer, batched=True, remove_columns=original_datasets['train'].column_names
    )
    stage1_model_path = train_model(
        train_dataset=train_dataset_s1_processed,
        eval_dataset=eval_dataset_processed,
        model_checkpoint=MODEL_NAME, # Start from base model
        output_dir=stage1_output_dir,
        num_train_epochs=1, # Train only for 1 epoch initially
        learning_rate=3e-5, # Slightly higher LR for initial stage?
        per_device_train_batch_size=8,
        run_name="Stage1_InitialTrain"
    )

    # --- Stage 2: E-Step ---
    # We need the original training data with integer labels for filtering logic inside E-step
    # We also need the unique IDs added earlier.
    filtered_train_dataset_s2 = run_e_step(
        model_checkpoint=stage1_model_path,
        original_train_dataset=original_datasets['train'], # Pass original data with labels and ID
        tokenizer=tokenizer,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        batch_size=16
    )

    # --- Stage 3: Training on Filtered Data ---
    stage2_output_dir = os.path.join(base_output_dir, "stage2")
    # Preprocess the *filtered* training data
    train_dataset_s2_processed = filtered_train_dataset_s2.map(
        preprocess_with_tokenizer, batched=True, remove_columns=filtered_train_dataset_s2.column_names
    )
    stage2_model_path = train_model(
        train_dataset=train_dataset_s2_processed,
        eval_dataset=eval_dataset_processed,
        model_checkpoint=stage1_model_path, # Continue training from stage 1 model
        # model_checkpoint=MODEL_NAME, # Or restart training from scratch on filtered data
        output_dir=stage2_output_dir,
        num_train_epochs=2, # Train for more epochs on cleaned data
        learning_rate=2e-5, # Lower LR for refinement?
        per_device_train_batch_size=8,
        run_name="Stage2_TrainFiltered"
    )

    # --- Final Evaluation on Test Set ---
    print("\n--- Final Evaluation on Test Set ---")
    print(f"Loading best model from Stage 2: {stage2_model_path}")
    final_model = AutoModelForCausalLM.from_pretrained(stage2_model_path, trust_remote_code=True, device_map='auto')
    final_tokenizer = AutoTokenizer.from_pretrained(stage2_model_path, trust_remote_code=True) # Load tokenizer saved with model

    final_eval_args = TrainingArguments(
        output_dir=os.path.join(base_output_dir, "final_eval"),
        per_device_eval_batch_size=16,
        remove_unused_columns=False,
        fp16=torch.cuda.is_available(),
    )
    data_collator = DataCollatorForSeq2Seq(final_tokenizer, label_pad_token_id=-100)
    compute_metrics_final = partial(compute_metrics, tokenizer=final_tokenizer)

    final_trainer = Trainer(
        model=final_model,
        args=final_eval_args,
        tokenizer=final_tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_final
    )

    test_results = final_trainer.evaluate(test_dataset_processed)
    print("Final Test Results:", test_results)

    # Log final test results to a summary file or new W&B run
    wandb.init(project=WANDB_PROJECT, name="FinalTestResults", reinit=True)
    wandb.log(test_results)
    wandb.finish()

    print("\nEM-like iterative refinement process finished.")