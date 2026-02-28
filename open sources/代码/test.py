"""
import numpy as np
import os

# 检查生成的数据
data_files = os.listdir("../dataset/annular_magnet1/")
print("生成的数据文件:", data_files)

# 加载一个数据文件验证格式
sample_data = np.load("../dataset/annular_magnet1/train_150_iter_100.npy")
print(f"数据形状: {sample_data.shape}")
print(f"样本数量: {len(sample_data)}")
"""


import torch

# 检查CUDA是否可用
print("CUDA可用状态：", torch.cuda.is_available())
# 查看可用GPU数量
print("可用GPU数量：", torch.cuda.device_count())
# 查看当前GPU名称
if torch.cuda.is_available():
    print("当前GPU名称：", torch.cuda.get_device_name(0))