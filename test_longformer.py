import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification # Longformer通常用于分类任务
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

# 设置环境变量避免内存碎片化
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# 设置CUDA_VISIBLE_DEVICES环境变量 (根据您的GPU配置进行调整)
os.environ["CUDA_VISIBLE_DEVICES"] = "0" # 假设使用单个GPU，您可以根据需要调整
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
# 请将此路径替换为您的Longformer模型检查点路径
model_checkpoint = 'results/longformer_results/checkpoint-24265' 
# model_checkpoint = 'results/longformer_results/checkpoint-14559' 

# 测试数据路径
test_data_path = 'data/aime_testdata_with_result.json' # 假设测试数据格式与Qwen相同
# test_data_path = 'data/testdata_with_result.json' # 假设测试数据格式与Qwen相同
# test_data_path = 'data/validationdata_with_result_500.json' # 假设测试数据格式与Qwen相同

# 加载数据集
def load_test_data(test_path):
    dataset = load_dataset('json', data_files={'test': test_path})
    return dataset['test']

# Longformer数据预处理函数
# Longformer通常接受文本对作为输入，并输出分类结果
def preprocess_function_longformer(examples, tokenizer, max_length=2048): # Longformer支持更长的序列
    sentences1 = examples['Sentence1']
    sentences2 = examples['Sentence2']
    # 假设您的labels是整数0或1
    labels = examples['labels'] 

    # 对于分类任务，通常将两个句子拼接起来，或者作为单独的输入处理
    # 这里使用tokenizer的batch_encode_plus来处理文本对，它会处理好special tokens和attention mask
    inputs = tokenizer(
        sentences1,
        sentences2,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors="pt" # 返回PyTorch张量，方便后续模型推理
    )
    
    # 将labels转换为torch.tensor
    inputs['labels'] = torch.tensor(labels, dtype=torch.long)
    
    return {
        'input_ids': inputs['input_ids'].tolist(), # 转回列表以便Dataset处理
        'attention_mask': inputs['attention_mask'].tolist(),
        'labels': inputs['labels'].tolist()
    }

# 计算评估指标函数 (与Qwen代码相同，因为指标计算方式不变)
def compute_metrics_batch(preds, refs):
    # 计算指标
    accuracy = accuracy_metric.compute(predictions=preds, references=refs)['accuracy']
    try:
        # 对于二分类任务，使用binary平均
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
    print("开始评估微调的Longformer模型...")
    
    # 加载模型和分词器
    print(f"从 {model_checkpoint} 加载分词器和模型...")
    # Longformer用于序列分类，所以使用AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, trust_remote_code=True)
    
    # 设置 Pad Token (对于Longformer，通常不需要特殊处理，除非模型配置有特定要求)
    if tokenizer.pad_token is None:
        print("警告: tokenizer.pad_token未设置，尝试设置为tokenizer.eos_token。")
        tokenizer.pad_token = tokenizer.eos_token # 或者根据需要添加新的pad token

    # 加载测试数据
    print(f"从 {test_data_path} 加载测试数据...")
    test_dataset = load_test_data(test_data_path)
    
    # 预处理数据
    print("预处理测试数据...")
    preprocess_with_tokenizer = partial(preprocess_function_longformer, tokenizer=tokenizer)
    
    # Longformer处理相对较长的序列，但仍应考虑内存限制
    # 这里我们一次性处理整个数据集，如果内存不足，可以考虑分批处理。
    # 对于Longformer，通常在训练阶段进行分批处理，评估阶段可以尝试一次性处理，如果失败再分批。
    processed_test_dataset = test_dataset.map(
        preprocess_with_tokenizer, 
        batched=True, 
        remove_columns=test_dataset.column_names,
        load_from_cache_file=False # 避免缓存文件问题
    )
    
    # 将列表转换为PyTorch张量，并设置格式为torch
    processed_test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

    print(f"正在加载模型进行评估...")
    # 仅在需要时加载模型，并在评估后释放
    # num_labels 应与您的分类任务的类别数量相匹配，例如二分类为2
    model = AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint,
        trust_remote_code=True,
        num_labels=2, # 根据您的任务类别数量设置
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        # max_memory={i: "18GiB" for i in range(torch.cuda.device_count())}, # 根据您的GPU显存调整
    )
    # 将模型设置为评估模式
    model.eval() 

    # 将模型移动到可用设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"模型已加载到: {device}")

    # 收集所有预测和真实标签
    all_predictions = []
    all_references = []

    # 定义数据加载器
    # 对于分类任务，通常不需要DataCollatorForSeq2Seq，直接使用默认collator即可
    from torch.utils.data import DataLoader
    
    # 较小的batch_size可以减少显存占用
    eval_batch_size = 16 # 可以根据您的GPU显存和Longformer的max_length调整
    dataloader = DataLoader(processed_test_dataset, batch_size=eval_batch_size, shuffle=False)

    print(f"评估总样本数: {len(processed_test_dataset)}")

    with torch.no_grad(): # 在推理过程中禁用梯度计算
        for batch_idx, batch in enumerate(dataloader):
            # 将批次移至设备
            inputs = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
            labels = batch['labels'].to(device) # 真实标签

            # 推理
            outputs = model(**inputs)
            logits = outputs.logits 
            
            # 从logits中获取预测标签
            # Longformer的输出是分类任务的logits，通常直接argmax得到类别
            predictions = torch.argmax(logits, dim=-1).cpu().numpy()
            
            # 将真实标签移回CPU
            references = labels.cpu().numpy()

            all_predictions.extend(predictions)
            all_references.extend(references)
            
            # 每200批次打印进度
            if batch_idx % 200 == 0:
                print(f"已处理 {batch_idx * eval_batch_size}/{len(processed_test_dataset)} 样本")
    
    # 清理模型以释放GPU内存
    del model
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
        results_dir = "./test_longformer_results_aime"
        os.makedirs(results_dir, exist_ok=True)
        
        with open(f"{results_dir}/test_metrics.json", "w") as f:
            json.dump(final_metrics, f, indent=2)
        
        print(f"测试结果已保存到 {results_dir}/test_metrics.json")
    else:
        print("警告: 未能收集到足够的预测结果和真实标签进行评估。")

if __name__ == "__main__":
    main()