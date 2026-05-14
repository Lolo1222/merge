import torch

if torch.cuda.is_available():
    device = torch.cuda.current_device()
    print(f"当前 CUDA 设备: {torch.cuda.get_device_name(device)}")

    # 检查 supports_float16 (适用于较新版本)
    if hasattr(torch.cuda.get_device_properties(device), 'supports_float16'):
        print(f"支持 FP16 (通过 supports_float16): {torch.cuda.get_device_properties(device).supports_float16}")
    else:
        major, minor = torch.cuda.get_device_capability(device)
        print(f"CUDA Capability Major: {major}, Minor: {minor}")
        # 根据 CUDA Capability 判断 FP16 支持 (这是一个大致的判断)
        supports_fp16_by_capability = (major >= 3)
        print(f"支持 FP16 (根据 CUDA Capability): {supports_fp16_by_capability}")

    # 检查 supports_bfloat16
    if hasattr(torch.cuda.get_device_properties(device), 'supports_bfloat16'):
        print(f"支持 BF16: {torch.cuda.get_device_properties(device).supports_bfloat16}")
    else:
        print("BF16 支持信息在当前 PyTorch 版本中不可用，请尝试升级 PyTorch。")
else:
    print("CUDA 不可用")