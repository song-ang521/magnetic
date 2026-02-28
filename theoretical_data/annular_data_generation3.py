'''
根据实际采集时磁传感器的位姿, 用理论模型生成对应的理论传感器值
'''
from annular_magnet_model import AnnularMagnetModel
from math import *
import numpy as np
import argparse#命令行参数解析（可以手动指定训练/测试模式、数据集路径）
from scipy.spatial.transform import Rotation as R#专业的旋转矩阵计算库，用于处理角度旋转
import os #操作系统库

# row*col = 25*3
sensor_positions = np.array([
	[0.08, 0.08, 0.0005], [0.04, 0.08, 0.0005], [0.0, 0.08, 0.0005], [-0.04, 0.08, 0.0005], [-0.08, 0.08, 0.0005],
	[0.08, 0.04, 0.0005], [0.04, 0.04, 0.0005], [0.0, 0.04, 0.0005], [-0.04, 0.04, 0.0005], [-0.08, 0.04, 0.0005],
    [0.08, 0.00, 0.0005], [0.04, 0.00, 0.0005], [0.0, 0.00, 0.0005], [-0.04, 0.00, 0.0005], [-0.08, 0.00, 0.0005],
    [0.08,-0.04, 0.0005], [0.04,-0.04, 0.0005], [0.0,-0.04, 0.0005], [-0.04,-0.04, 0.0005], [-0.08,-0.04, 0.0005],
    [0.08,-0.08, 0.0005], [0.04,-0.08, 0.0005], [0.0,-0.08, 0.0005], [-0.04,-0.08, 0.0005], [-0.08,-0.08, 0.0005]
])

def sensor_data(annular_model, Trans_gm, Rot_gm):#当成计算器来理解，输入「磁铁模型」「磁铁位置」「磁铁旋转矩阵」，输出 25 个传感器的磁场数据
    iframe_sensor_data = np.zeros(0, dtype=np.float32)
    Trans_gm = Trans_gm.reshape(3, 1)#把磁铁位置转成3行1列的列向量（矩阵计算要求）
    for i in range(len(sensor_positions)):
        # i-th sensor position in global frame
        pos_gsi = np.array([sensor_positions[i]]).T  # 第二种定位模型需要列向量
        # print("pos_gsi: \n", pos_gsi)

        # i-th sensor position in magnet frame
        # R_gm = Rot(alpha, beta, gamma)
        pos_lsi = np.transpose(Rot_gm).dot(pos_gsi - Trans_gm)
        # print("pos_lsi: \n", pos_lsi)

        # i-th sensor value in magnet frame
        B_lsi = annular_model.Bannular(pos_lsi[0][0], pos_lsi[1][0], pos_lsi[2][0])

        # i-th sensor value in global frame
        B_gsi = Rot_gm.dot(np.array([B_lsi]).T)
        # print("B_gsi: \n", B_gsi)
        iframe_sensor_data = np.append(iframe_sensor_data, B_gsi)
    return iframe_sensor_data



def arg_config():#命令行参数配置
    #创建一个参数解析器
    parser = argparse.ArgumentParser(description='Magnetic data generation for an annular magnet')
    #添加第一个参数，运行模式（--status），没有输入，默认train。help是提示功能，只能输入这两个。
    parser.add_argument('--status', type=str, default="train", help='train or test')
    #添加数据集路径
    parser.add_argument('--dataset_dir', type=str, 
                        default="/home/eea/magnetic_review/theoretical_data/dataset/magnet_19mm_3", help='save dir')
    return parser.parse_args()

if __name__ == '__main__':
    print("Hello, Python")
    # N35 NdFeB annular Magnet
    a = 12.5 * 10**-3                  # half length of the annular magnet (m)
    r_outer = 9.5 * 10**-3          # outer radius (m)
    r_inner = 6.65 * 10**-3          # inner radius (m)
    M = 890000                    # 充磁强度  ssj2 (没有影响)

    config = arg_config()

    annular_model = AnnularMagnetModel(a=a, r_outer=r_outer, r_inner=r_inner, M=M)

    all_sensor_data = np.zeros((0, 82), dtype=np.float32)       # modify 1

    if config.status == "train":
        file_list = ["train_33.txt", "train_43.txt", "train_53.txt", "train_63.txt", "train_73.txt", 
                    "train_83.txt", "train_93.txt", "train_103.txt", "train_113.txt", "train_123.txt"]
        # file_list = ["train_133.txt", "train_143.txt", "train_153.txt"]    
    else:
        # file_list = ["test_33.txt", "test_43.txt", "test_53.txt", "test_63.txt", "test_73.txt", 
        #             "test_83.txt", "test_93.txt", "test_103.txt", "test_113.txt", "test_123.txt"]
        file_list = ["test_133.txt", "test_143.txt", "test_153.txt"]
    for file_name in file_list:
        iter = 0
        file_path = os.path.join(config.dataset_dir, file_name)
        if not os.path.exists(file_path):
            continue

        data = np.loadtxt(file_path, delimiter=",")
        for row_i in np.arange(data.shape[0]):
            x, y, z = data[row_i, 75]/1e3, data[row_i, 76]/1e3, data[row_i, 77]/1e3
            alpha, beta, gamma = data[row_i, 78], data[row_i, 79], data[row_i, 80]

           # generate theoretical data
            pos_vec = np.array([x, y, z]) 
            ori_vec = np.array([alpha, beta, gamma])
            Bt = annular_model.get_Bt()

            R_gm = R.from_euler('XYZ', [alpha, beta, gamma], degrees=True)
            magnet_pose = np.append(pos_vec * 1e3, ori_vec)  # unit: m -> mm
            magnet_prop = np.append(magnet_pose, Bt*1e8)
            
            iframe_sensor_data = sensor_data(annular_model, pos_vec, R_gm.as_matrix()) * 1e6        # unit: T -> uT
            iframe_sensor_data = np.append(iframe_sensor_data, magnet_prop)
            if (iter % 100 == 99) or (iter == 0):
                print("iter=%d, z=%.4f, x=%.4f, y=%.4f, alpha=%d, beta=%d, gamma=%d\r" 
                    % (iter, z, x, y, alpha, beta, gamma))
                print("1-th sensor data: ", iframe_sensor_data[0:3])
            all_sensor_data = np.append(all_sensor_data, iframe_sensor_data.reshape(1, 82), axis=0)     # modified 3
            iter = iter+1
        
        # save a file at each step on the z axis
        if config.status == "train": 
            file_name = file_name.replace("train", "gt")
        else:
            file_name = file_name.replace("test", "gst")
        path_name = os.path.join(config.dataset_dir, file_name)
        print("save path name: ", path_name)
        np.savetxt(path_name, all_sensor_data, delimiter=",")
        all_sensor_data = np.zeros((0, 82), dtype=np.float32)       # 重置 modified 4


