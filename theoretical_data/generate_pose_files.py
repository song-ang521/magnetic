import numpy as np
import os

def generate_pose_files(dataset_dir, file_prefixes, z_base, num_samples=1000):
    """
    生成包含磁铁位姿数据的txt文件
    
    参数:
        dataset_dir: 文件保存目录
        file_prefixes: 文件前缀列表 (如 ["train_", "test_"])
        z_base: z轴基础值 (不同文件对应不同z值)
        num_samples: 每个文件生成的样本数
    """
    # 创建目录（如果不存在）
    os.makedirs(dataset_dir, exist_ok=True)
    
    for idx, prefix in enumerate(file_prefixes):
        # 构造文件名 (如 train_33.txt, test_133.txt)
        z_value = z_base + idx * 10  # 每个文件z值递增10mm
        file_name = f"{prefix}{z_value}.txt"
        file_path = os.path.join(dataset_dir, file_name)
        
        # 初始化数据矩阵 (num_samples行 × 81列)
        # 前75列：填充0（占位），75-80列：位姿数据，81列：预留
        data = np.zeros((num_samples, 81), dtype=np.float32)
        
        # 生成模拟位姿数据
        for row in range(num_samples):
            # 1. 位置数据 (x, y, z) - 模拟小范围随机变化
            data[row, 75] = np.random.uniform(-10, 10)  # x (mm)
            data[row, 76] = np.random.uniform(-10, 10)  # y (mm)
            data[row, 77] = z_value + np.random.uniform(-0.5, 0.5)  # z (mm)
            
            # 2. 旋转角度 (alpha, beta, gamma) - 0-360度随机
            data[row, 78] = np.random.uniform(0, 360)  # alpha
            data[row, 79] = np.random.uniform(0, 360)  # beta
            data[row, 80] = np.random.uniform(0, 360)  # gamma
        
        # 保存文件
        np.savetxt(file_path, data, delimiter=",", fmt="%.6f")
        print(f"已生成文件: {file_path} (样本数: {num_samples})")

if __name__ == "__main__":
    # 配置参数
    dataset_dir = "/home/eea/magnetic_review/theoretical_data/dataset/magnet_19mm_3"  # 和主程序路径一致
    num_samples_per_file = 2000  # 每个文件生成100个样本（可根据需要调整）
    
    # 生成train文件 (train_33.txt ~ train_123.txt)
    train_prefixes = [
        "train_", "train_", "train_", "train_", "train_",
        "train_", "train_", "train_", "train_", "train_"
    ]
    generate_pose_files(dataset_dir, train_prefixes, z_base=33, num_samples=num_samples_per_file)
    
    # 生成test文件 (test_133.txt ~ test_153.txt)
    test_prefixes = ["test_", "test_", "test_"]
    generate_pose_files(dataset_dir, test_prefixes, z_base=133, num_samples=num_samples_per_file)
    
    print("\n所有文件生成完成！")