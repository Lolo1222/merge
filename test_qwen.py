import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from datasets import load_dataset
import evaluate
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
import random
import os
from functools import partial
import json
import gc
import torch.cuda
from datasets import concatenate_datasets

# 设置环境变量避免内存碎片化
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# 设置CUDA_VISIBLE_DEVICES环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
# 禁用tokenizers并行以避免死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 固定随机种子
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# 加载评估指标
accuracy_metric = evaluate.load("accuracy")

# 模型路径
# model_checkpoint = 'results/origin_qwen2.5_results_direct_label/checkpoint-14556'
model_checkpoint = 'origin_final_model_qwen2.5_direct_label'

# 测试数据路径
test_data_path = 'data/validationdata_with_result_500.json'

# 加载数据集
def load_test_data(test_path):
    dataset = load_dataset('json', data_files={'test': test_path})
    return dataset['test']

# 数据预处理函数 (与训练时相同)
def preprocess_function(examples, tokenizer, max_length=2080):
    sentences1 = examples['Sentence1']
    sentences2 = examples['Sentence2']
    labels_int = examples['labels']

    prompts = [
        f"Determine if the following two sentences are semantically equivalent. Output only '0' (not equivalent) or '1' (equivalent).\nSentence 1: {s1}\nSentence 2: {s2}\nOutput:"
        for s1, s2 in zip(sentences1, sentences2)
    ]
    label_texts = [str(l) for l in labels_int]

    # Tokenize prompts
    model_inputs = tokenizer(prompts, add_special_tokens=True, truncation=False, padding=False)
    
    # Tokenize labels
    label_outputs = tokenizer(label_texts, add_special_tokens=False, truncation=False, padding=False)

    final_input_ids = []
    final_attention_mask = []
    final_labels = []

    for i in range(len(prompts)):
        prompt_ids = model_inputs['input_ids'][i]
        prompt_attention_mask = model_inputs['attention_mask'][i]
        label_ids = label_outputs['input_ids'][i]

        # 拼接prompt和label
        input_ids = prompt_ids + label_ids
        attention_mask = prompt_attention_mask + [1] * len(label_ids)
        labels = [-100] * len(prompt_ids) + label_ids

        # 截断
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            attention_mask = attention_mask[:max_length]
            labels = labels[:max_length]
            if all(l == -100 for l in labels):
                print(f"警告: 样本 {i} 截断后丢失了所有有效标签。")

        final_input_ids.append(input_ids)
        final_attention_mask.append(attention_mask)
        final_labels.append(labels)

    return {
        'input_ids': final_input_ids,
        'attention_mask': final_attention_mask,
        'labels': final_labels,
    }

# 计算评估指标函数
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

def main():
    print("开始评估微调的Qwen模型...")
    
    # 加载模型和分词器
    print(f"从 {model_checkpoint} 加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, trust_remote_code=True)
    
    # 设置 Pad Token
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            print("将pad_token设置为eos_token")
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            print("将pad_token设置为unk_token")
            tokenizer.pad_token = tokenizer.unk_token
        else:
            print("警告: 未找到pad_token或eos_token，添加新的pad token。")
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    # 加载测试数据
    print(f"从 {test_data_path} 加载测试数据...")
    test_dataset = load_test_data(test_data_path)
    
    # 预处理数据 - 减小处理批次大小
    print("预处理测试数据...")
    preprocess_with_tokenizer = partial(preprocess_function, tokenizer=tokenizer, max_length=2080)
    
    # 分批处理数据集
    batch_size = 2000  # 减小批处理大小以降低内存使用
    num_samples = len(test_dataset)
    eval_chunk_size = 2000  # 每次评估的样本数量
    
    # 收集所有预测和真实标签
    all_predictions = []
    all_references = []
    
    # 分批处理和评估
    for start_idx in range(0, num_samples, eval_chunk_size):
        # 清理内存
        gc.collect()
        torch.cuda.empty_cache()
        
        end_idx = min(start_idx + eval_chunk_size, num_samples)
        print(f"\n处理并评估样本 {start_idx} 到 {end_idx}...")
        
        # 选择当前批次的数据
        current_chunk = test_dataset.select(range(start_idx, end_idx))
        
        # 分批处理当前块
        processed_batches = []
        for i in range(0, len(current_chunk), batch_size):
            sub_end_idx = min(i + batch_size, len(current_chunk))
            print(f"  处理子批次 {i} 到 {sub_end_idx}...")
            batch = current_chunk.select(range(i, sub_end_idx))
            processed_batch = batch.map(
                preprocess_with_tokenizer, 
                batched=True, 
                remove_columns=current_chunk.column_names
            )
            processed_batches.append(processed_batch)
        
        # 合并处理后的批次
        if len(processed_batches) > 1:
            current_processed = concatenate_datasets(processed_batches)
        else:
            current_processed = processed_batches[0]
        
        print(f"  正在加载模型进行批次评估...")
        # 仅在需要时加载模型，并在评估后释放
        model = AutoModelForCausalLM.from_pretrained(
            model_checkpoint,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto",
            max_memory={i: "18GiB" for i in range(3)},  # 降低每个GPU使用的显存上限
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        
        # 数据收集器
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            label_pad_token_id=-100,
            pad_to_multiple_of=8
        )
        
        # 每个评估批次使用非常小的批大小
        training_args = TrainingArguments(
            output_dir="./test_qwen_results",
            per_device_eval_batch_size=1,
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
            remove_unused_columns=False,
            dataloader_num_workers=0,  # 避免多进程引起的问题
            dataloader_pin_memory=False,  # 关闭pin_memory以降低内存使用
            eval_accumulation_steps=4,  # 降低累积步数
        )
        
        # 手动管理评估过程而不是使用trainer.evaluate()
        trainer = Trainer(
            model=model,
            args=training_args,
            tokenizer=tokenizer,
            data_collator=data_collator,
        )
        
        print(f"  评估当前批次...")
        # 手动评估当前批次
        predictions = []
        references = []
        
        for batch_idx, batch in enumerate(trainer.get_eval_dataloader(current_processed)):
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
                        predictions.append(int(pred_text))
                    else:
                        predictions.append(0)
                    
                    if true_text in ['0', '1']:
                        references.append(int(true_text))
                    else:
                        if len(predictions) > len(references):
                            predictions.pop()
            
            # 每10个批次打印进度
            if batch_idx % 200 == 0:
                print(f"    已处理 {batch_idx}/{len(current_processed)} 批次")
        
        # 添加到总体结果
        all_predictions.extend(predictions)
        all_references.extend(references)
        
        # 打印当前批次的指标
        if predictions and references and len(predictions) == len(references):
            batch_metrics = compute_metrics_batch(predictions, references)
            print(f"  当前批次指标: accuracy={batch_metrics['accuracy']:.4f}, f1={batch_metrics['f1']:.4f}")
        
        # 清理模型以释放GPU内存
        del model, data_collator, trainer
        gc.collect()
        torch.cuda.empty_cache()
    
    # 计算整体指标
    if all_predictions and all_references and len(all_predictions) == len(all_references):
        final_metrics = compute_metrics_batch(all_predictions, all_references)
        
        # 打印结果
        print("\n最终测试结果:")
        for metric_name, value in final_metrics.items():
            print(f"{metric_name}: {value:.4f}")
        
        # 保存结果到文件
        results_dir = "./test_results"
        os.makedirs(results_dir, exist_ok=True)
        
        with open(f"{results_dir}/test_metrics.json", "w") as f:
            json.dump(final_metrics, f, indent=2)
        
        print(f"测试结果已保存到 {results_dir}/test_metrics.json")
    else:
        print("警告: 未能收集到足够的预测结果和真实标签进行评估。")

if __name__ == "__main__":
    main()
