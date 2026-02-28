import os

dataset_dir = "../dataset/annular_magnet1"

# 检查目录是否存在
if not os.path.exists(dataset_dir):
    print(f"警告: 数据集目录 {dataset_dir} 不存在")
    print("正在创建目录...")
    os.makedirs(dataset_dir, exist_ok=True)
else:
    print(f"数据集目录找到: {dataset_dir}")
    print(f"目录内容: {os.listdir(dataset_dir)}")