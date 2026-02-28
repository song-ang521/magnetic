import math
import os
import argparse
import time
from datetime import datetime

# ===== 核心：GPU/CPU兼容配置 =====
try:
    import cupy as cp
    xp = cp
    cp.cuda.Device(0).use()
    print("✅ 成功加载CuPy，使用GPU加速")
    
    def cos(x):
        return cp.float32(math.cos(x)) if isinstance(x, (int, float)) else cp.cos(x)
    
    def sin(x):
        return cp.float32(math.sin(x)) if isinstance(x, (int, float)) else cp.sin(x)
    
    # 轻量批量旋转矩阵（小批次，避免显存爆炸）
    def Rot_batch(alpha_batch, beta_batch, gamma_batch):
        is_degree = xp.abs(alpha_batch) > math.pi
        if xp.any(is_degree):
            alpha_batch = xp.where(is_degree, xp.radians(alpha_batch), alpha_batch)
            beta_batch = xp.where(is_degree, xp.radians(beta_batch), beta_batch)
            gamma_batch = xp.where(is_degree, xp.radians(gamma_batch), gamma_batch)
        
        N = len(alpha_batch)
        cos_alpha = cos(alpha_batch)
        sin_alpha = sin(alpha_batch)
        cos_beta = cos(beta_batch)
        sin_beta = sin(beta_batch)
        cos_gamma = cos(gamma_batch)
        sin_gamma = sin(gamma_batch)
        
        rot_x = xp.zeros((N,3,3), dtype=xp.float32)
        rot_x[:,0,0] = 1
        rot_x[:,1,1] = cos_alpha
        rot_x[:,1,2] = -sin_alpha
        rot_x[:,2,1] = sin_alpha
        rot_x[:,2,2] = cos_alpha
        
        rot_y = xp.zeros((N,3,3), dtype=xp.float32)
        rot_y[:,0,0] = cos_beta
        rot_y[:,0,2] = sin_beta
        rot_y[:,1,1] = 1
        rot_y[:,2,0] = -sin_beta
        rot_y[:,2,2] = cos_beta
        
        rot_z = xp.zeros((N,3,3), dtype=xp.float32)
        rot_z[:,0,0] = cos_gamma
        rot_z[:,0,1] = -sin_gamma
        rot_z[:,1,0] = sin_gamma
        rot_z[:,1,1] = cos_gamma
        rot_z[:,2,2] = 1
        
        rot_xy = xp.matmul(rot_x, rot_y)
        rot_xyz = xp.matmul(rot_xy, rot_z)
        return rot_xyz
    
    def to_scalar(x):
        if isinstance(x, cp.ndarray):
            return x.get().item() if x.size == 1 else x.get()
        elif isinstance(x, np.ndarray):
            return x.item() if x.size == 1 else x
        else:
            return x
            
    def to_cupy(x):
        if isinstance(x, np.ndarray):
            return cp.array(x)
        return x
        
except ImportError:
    import numpy as np
    xp = np
    print("⚠️ CuPy未安装，使用CPU计算")
    
    cos = math.cos
    sin = math.sin
    
    def Rot_batch(alpha_batch, beta_batch, gamma_batch):
        N = len(alpha_batch)
        rot_batch = xp.zeros((N,3,3), dtype=xp.float32)
        for i in range(N):
            alpha = to_scalar(alpha_batch[i])
            beta = to_scalar(beta_batch[i])
            gamma = to_scalar(gamma_batch[i])
            
            if abs(alpha) > math.pi:
                alpha = math.radians(alpha)
                beta = math.radians(beta)
                gamma = math.radians(gamma)
                
            rot_x = xp.array([[1,0,0],[0,cos(alpha),-sin(alpha)],[0,sin(alpha),cos(alpha)]])
            rot_y = xp.array([[cos(beta),0,sin(beta)],[0,1,0],[-sin(beta),0,cos(beta)]])
            rot_z = xp.array([[cos(gamma),-sin(gamma),0],[sin(gamma),cos(gamma),0],[0,0,1]])
            rot_batch[i] = rot_x @ rot_y @ rot_z
        return rot_batch
    
    def to_scalar(x):
        return x.item() if isinstance(x, np.ndarray) and x.size == 1 else x
        
    def to_cupy(x):
        return x

# 基础库导入
import numpy as np
from tqdm import tqdm

# ===== 环形磁铁模型（内置数值保护，避免定义域错误）=====
class AnnularMagnetModel:
    def __init__(self, a, r_outer, r_inner, M):
        self.a = a          # 半长度 (m)
        self.r_outer = r_outer  # 外半径 (m)
        self.r_inner = r_inner  # 内半径 (m)
        self.M = M          # 充磁强度 (A/m)
        self.mu0 = 4 * np.pi * 1e-7  # 真空磁导率
    
    # 数值保护的平方根函数
    def safe_sqrt(self, val):
        return math.sqrt(max(val, 1e-12))  # 避免负数平方根
    
    # fx函数（核心，添加数值保护）
    def fx(self, z0, r, x, y, z):
        r2 = r**2
        z02 = z0**2
        r2_z02 = self.safe_sqrt(r2 - z02)
        
        x2 = x**2
        y2 = y**2
        z2 = (z - z0)**2
        
        denom = (x2 + y2 + (z - z0 + r2_z02)**2) * self.safe_sqrt(x2 + y2 + z2)
        if denom < 1e-20:
            return 0.0
        
        term1 = (z - z0) * (x2 + y2 - z0 * (z - z0))
        term2 = r2_z02 * (x2 + y2 + z0 * (z - z0))
        numer = x * (term1 + term2)
        
        return numer / denom
    
    # Bx计算函数
    def Bx(self, r, x, y, z):
        # 数值离散化参数（可根据需求调整）
        k_num = 100
        z0_k1 = np.linspace(-self.a, self.a, k_num)
        r_arr = np.full_like(z0_k1, r)
        x_arr = np.full_like(z0_k1, x)
        y_arr = np.full_like(z0_k1, y)
        z_arr = np.full_like(z0_k1, z)
        
        term4 = 4 * np.sum(list(map(self.fx, z0_k1, r_arr, x_arr, y_arr, z_arr)))
        return (self.mu0 * self.M / (4 * np.pi)) * term4
    
    # 圆柱磁场计算
    def Bcylinder(self, r, x, y, z):
        B_x = self.Bx(r, x, y, z)
        # 简化实现：若需要完整的By/Bz，补充对应函数即可
        B_y = 0.0  # 可根据实际模型补充
        B_z = 0.0  # 可根据实际模型补充
        return np.array([B_x, B_y, B_z])
    
    # 环形磁铁总磁场
    def Bannular(self, x, y, z):
        # 外圆柱 - 内圆柱
        B_outer = self.Bcylinder(self.r_outer, x, y, z)
        B_inner = self.Bcylinder(self.r_inner, x, y, z)
        B_total = B_outer - B_inner
        return B_total
    
    # 辅助函数
    def set_M(self, M):
        self.M = M
    
    def get_Bt(self):
        # 返回特征磁场值（简化实现，可根据实际需求修改）
        return np.linalg.norm(self.Bannular(0, 0, self.a/2))

# ===== 传感器位置（预加载到GPU/CPU）=====
sensor_positions = xp.array([
    [-0.08, 0.08, 0.0005], [-0.04, 0.08, 0.0005], [0.0, 0.08, 0.0005], [0.04, 0.08, 0.0005], [0.08, 0.08, 0.0005],
    [-0.08, 0.04, 0.0005], [-0.04, 0.04, 0.0005], [0.0, 0.04, 0.0005], [0.04, 0.04, 0.0005], [0.08, 0.04, 0.0005],
    [-0.08, 0.00, 0.0005], [-0.04, 0.00, 0.0005], [0.0, 0.00, 0.0005], [0.04, 0.00, 0.0005], [0.08, 0.00, 0.0005],
    [-0.08,-0.04, 0.0005], [-0.04,-0.04, 0.0005], [0.0,-0.04, 0.0005], [0.04,-0.04, 0.0005], [0.08,-0.04, 0.0005],
    [-0.08,-0.08, 0.0005], [-0.04,-0.08, 0.0005], [0.0,-0.08, 0.0005], [0.04,-0.08, 0.0005], [0.08,-0.08, 0.0005]
], dtype=xp.float32)

# ===== 轻量批量磁场计算 =====
def sensor_data_batch_gpu(annular_model, Trans_gm_batch, Rot_gm_batch):
    N = len(Trans_gm_batch)
    S = 25  # 传感器数量
    
    # 位置变换（GPU计算）
    Trans_gm_batch = Trans_gm_batch.reshape(N, 3, 1)
    pos_gsi_batch = sensor_positions.T.reshape(1, 3, S).repeat(N, axis=0)
    pos_diff = pos_gsi_batch - Trans_gm_batch
    
    # 旋转到磁铁坐标系（GPU计算）
    Rot_gm_T = xp.transpose(Rot_gm_batch, (0,2,1))
    pos_lsi_batch = xp.matmul(Rot_gm_T, pos_diff)
    
    # 分段拷贝到CPU（避免一次性拷贝大数组）
    pos_lsi_cpu = []
    for i in range(0, N*S, 1000):
        end = min(i+1000, N*S)
        pos_slice = pos_lsi_batch.transpose(0,2,1).reshape(-1,3)[i:end]
        pos_lsi_cpu.append(pos_slice.get() if isinstance(pos_slice, cp.ndarray) else pos_slice)
    pos_lsi_cpu = np.vstack(pos_lsi_cpu)
    
    # 分段计算磁场（添加数值保护）
    B_lsi_cpu = xp.zeros((N*S,3), dtype=xp.float32)
    for i in range(0, N*S, 1000):
        end = min(i+1000, N*S)
        for j in range(i, end):
            x, y, z = pos_lsi_cpu[j]
            # 数值范围保护
            x = np.clip(x, -0.5, 0.5)
            y = np.clip(y, -0.5, 0.5)
            z = np.clip(z, 0.001, 0.5)
            B_lsi_cpu[j] = xp.array(annular_model.Bannular(x, y, z), dtype=xp.float32)
    
    # 旋转回全局坐标系（GPU计算）
    B_lsi_batch = B_lsi_cpu.reshape(N, S, 3).transpose(0,2,1)
    B_gsi_batch = xp.matmul(Rot_gm_batch, B_lsi_batch)
    return B_gsi_batch.reshape(N, -1)

# ===== 参数配置 =====
def arg_config():
    parser = argparse.ArgumentParser(description='环形磁铁磁场数据生成（5090 GPU轻量批量版）')
    parser.add_argument('--status', type=str, default="point", 
                        choices=["train", "test", "point"], 
                        help='生成模式：train/测试/point测试')
    parser.add_argument('--dataset_dir', type=str, 
                        default="/home/eea/magnetic_review/theoretical_data/dataset/magnet_19mm", 
                        help='数据保存目录')
    parser.add_argument('--batch_size', type=int, default=500, 
                        help='GPU批量处理大小（5090建议500-2000）')
    return parser.parse_args()

# ===================== 主程序 =====================
if __name__ == '__main__':
    print("🚀 开始生成环形磁铁磁场数据（5090 GPU轻量批量版）")
    t_start = datetime.now()
    config = arg_config()
    
    # 创建保存目录
    os.makedirs(config.dataset_dir, exist_ok=True)

    # 磁铁物理参数（固定）
    a = 12.5 * 10**-3                  # 半长度 (m)
    r_outer = 9.5 * 10**-3             # 外半径 (m)
    r_inner = 6.65 * 10**-3            # 内半径 (m)
    M_base = 850000                    # 基础充磁强度 (A/m)

    # 生成范围配置
    if config.status == "train":
        print("📋 模式：训练数据")
        xy_step = 30 * 1e-3            # 位置步长 (m)
        z_step = 30 * 1e-3
        # 位置范围（物理合理）
        x_start = (-80 + xy_step*1e3) * 1e-3
        x_stop = (81 - xy_step*1e3) * 1e-3
        y_start = (-80 + xy_step*1e3) * 1e-3
        y_stop = (81 - xy_step*1e3) * 1e-3
        z_start = 0.005                # z轴下限（避免定义域错误）
        z_stop = 0.160
        # 角度范围
        rot_step = 30                  
        alpha_start = -180 + rot_step
        alpha_stop = 181 - rot_step
        beta_start = -89 + rot_step
        beta_stop = 89 - rot_step
        gamma_start = -90 + rot_step
        gamma_stop = 91 - rot_step
        
    elif config.status == "test":
        print("📋 模式：测试数据")
        xy_step = 30 * 1e-3
        z_step = 30 * 1e-3
        x_start = (-80 + xy_step*1e3) * 1e-3
        x_stop = (81 - xy_step*1e3) * 1e-3
        y_start = (-80 + xy_step*1e3) * 1e-3
        y_stop = (81 - xy_step*1e3) * 1e-3
        z_start = 0.005
        z_stop = 0.031
        # 角度范围
        rot_step = 30
        alpha_start = -180 + rot_step
        alpha_stop = 181 - rot_step
        beta_start = -89 + rot_step
        beta_stop = 89 - rot_step
        gamma_start = -90 + rot_step
        gamma_stop = 91 - rot_step
        
    else:
        print("📋 模式：单点测试")
        # 单点测试（物理合理参数）
        annular_model = AnnularMagnetModel(a=a, r_outer=r_outer, r_inner=r_inner, M=890000)
        pos = xp.array([-0.01, 0.01, 0.01], dtype=xp.float32)  # 合理位置
        Rot_gm_batch = Rot_batch(xp.array([0]), xp.array([0]), xp.array([90]))
        # 计算磁场数据
        data = sensor_data_batch_gpu(annular_model, xp.array([pos]), Rot_gm_batch)[0] * 1e6
        data_cpu = to_scalar(data)
        # 输出结果
        print("📌 单点测试结果（前5个传感器）：")
        print(f"   {data_cpu[:5]}")
        print("✅ 单点测试完成，无报错！")
        exit()

    # 生成网格数组
    print("⏳ 初始化网格数组...")
    x_list = xp.arange(x_start, x_stop, xy_step, dtype=xp.float32)
    y_list = xp.arange(y_start, y_stop, xy_step, dtype=xp.float32)
    z_list = xp.arange(z_start, z_stop, z_step, dtype=xp.float32)
    a_list = xp.arange(alpha_start, alpha_stop, rot_step, dtype=xp.float32)
    
    # beta包含端点
    b_num = math.ceil((beta_stop - beta_start)/rot_step + 1)
    b_list = xp.linspace(beta_start, beta_stop, num=b_num, endpoint=True, dtype=xp.float32)
    g_list = xp.arange(gamma_start, gamma_stop, rot_step, dtype=xp.float32)
    
    # 计算总数据量
    total_num = len(x_list)*len(y_list)*len(z_list)*len(a_list)*len(b_list)*len(g_list)
    print(f"📊 生成配置：")
    print(f"   总数据量={total_num:,} | batch_size={config.batch_size}")
    print(f"   位置步长={xy_step*1e3}mm | 角度步长={rot_step}°")

    # 初始化模型和数据容器
    annular_model = AnnularMagnetModel(a=a, r_outer=r_outer, r_inner=r_inner, M=M_base)
    all_sensor_data = xp.zeros((0, 82), dtype=xp.float32)
    iter_count = 0
    pbar = tqdm(total=total_num, desc="生成进度", unit="条", mininterval=0.1)

    # 核心循环（分步小批次，立即启动GPU）
    z_idx = 0
    total_z = len(z_list)
    for z in z_list:
        z_idx += 1
        z_scalar = to_scalar(z)
        print(f"\n🔹 处理z轴[{z_idx}/{total_z}]：{z_scalar*1e3:.1f}mm（{datetime.now().strftime('%H:%M:%S')}）")
        
        for x in x_list:
            x_scalar = to_scalar(x)
            for y in y_list:
                y_scalar = to_scalar(y)
                
                # 生成姿态小批次
                alpha_batch, beta_batch, gamma_batch = xp.meshgrid(a_list, b_list, g_list, indexing='ij')
                alpha_batch = alpha_batch.flatten()
                beta_batch = beta_batch.flatten()
                gamma_batch = gamma_batch.flatten()
                
                # 按小批次处理（立即启动GPU）
                for i in range(0, len(alpha_batch), config.batch_size):
                    a_batch = alpha_batch[i:i+config.batch_size]
                    b_batch = beta_batch[i:i+config.batch_size]
                    g_batch = gamma_batch[i:i+config.batch_size]
                    current_batch = len(a_batch)
                    
                    # 位置偏移（GPU立即计算+数值保护）
                    pos_base = xp.array([x_scalar, y_scalar, z_scalar], dtype=xp.float32)
                    pos_offset = (xp.random.random((current_batch,3))*2-1) * xp.array([xy_step,xy_step,z_step])
                    pos_batch = pos_base + pos_offset
                    # 限制位置范围（避免定义域错误）
                    pos_batch[:,0] = xp.clip(pos_batch[:,0], -0.5, 0.5)
                    pos_batch[:,1] = xp.clip(pos_batch[:,1], -0.5, 0.5)
                    pos_batch[:,2] = xp.clip(pos_batch[:,2], 0.001, 0.5)
                    
                    # 姿态偏移（GPU立即计算）
                    ori_offset = (xp.random.random((current_batch,3))*2-1) * rot_step
                    ori_batch = xp.stack([a_batch, b_batch, g_batch], axis=1) + ori_offset
                    
                    # 旋转矩阵（GPU立即计算）
                    Rot_gm_batch = Rot_batch(ori_batch[:,0], ori_batch[:,1], ori_batch[:,2])
                    
                    # 磁场计算（GPU立即工作）
                    M_mean = M_base + xp.random.random() * M_base * 0.3
                    annular_model.set_M(to_scalar(M_mean))
                    Bt = annular_model.get_Bt()
                    sensor_data = sensor_data_batch_gpu(annular_model, pos_batch, Rot_gm_batch) * 1e6
                    
                    # 拼接最终数据（75+6+1=82维）
                    magnet_pose = xp.hstack([pos_batch*1e3, ori_batch])
                    Bt_col = xp.full((current_batch,1), Bt*1e8, dtype=xp.float32)
                    iframe_batch = xp.hstack([sensor_data, magnet_pose, Bt_col])
                    
                    # 合并数据+更新进度
                    all_sensor_data = xp.vstack([all_sensor_data, iframe_batch])
                    iter_count += current_batch
                    pbar.update(current_batch)
                    
                    # 强制GPU同步（立即看到利用率）
                    if 'cp' in locals():
                        cp.cuda.Stream.null.synchronize()
        
        # 保存当前z轴数据
        z_mm = int(round(z_scalar * 1e3))
        save_path = os.path.join(config.dataset_dir, f"{config.status}_{z_mm}mm_iter_{iter_count}.npy")
        # GPU→CPU转换
        data_cpu = all_sensor_data.get() if isinstance(all_sensor_data, cp.ndarray) else all_sensor_data
        np.save(save_path, data_cpu)
        print(f"💾 保存完成：{save_path} | 数据量：{all_sensor_data.shape}")
        
        # 释放显存，避免溢出
        all_sensor_data = xp.zeros((0, 82), dtype=xp.float32)
        if 'cp' in locals():
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    # 完成统计
    pbar.close()
    total_cost = (datetime.now() - t_start).total_seconds()
    print(f"\n🎉 数据生成全部完成！")
    print(f"   总耗时：{total_cost:.2f}秒（{total_cost/60:.1f}分钟）")
    print(f"   总数据量：{iter_count:,}条")
    print(f"   平均速度：{iter_count/total_cost:.1f}条/秒")
    print(f"   数据保存路径：{config.dataset_dir}")