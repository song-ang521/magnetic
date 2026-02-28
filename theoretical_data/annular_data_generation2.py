'''
模拟实际传感器阵列存在传感器位置偏移的情况
(传感器位置上加随机偏置噪声)
'''
from annular_magnet_model import AnnularMagnetModel
from math import *
import numpy as np
import argparse
from scipy.spatial.transform import Rotation as R
import os


def Rot(alpha, beta, gamma):
    '''
    全局坐标系{g}沿着x-, y-, z-轴依次旋转alpha, beta, gamma角度得到磁铁坐标系{m}
    R_gm = Rx(alpha)*Ry(beta)*Rz(gamma)
    '''
    rot_x = np.array([[1, 0, 0],
                      [0, cos(alpha), -sin(alpha)],
                      [0, sin(alpha), cos(alpha)]])
    
    rot_y = np.array([[cos(beta), 0, sin(beta)],
                      [0, 1, 0],
                      [-sin(beta), 0, cos(beta)]])

    rot_z = np.array([[cos(gamma), -sin(gamma), 0],
                      [sin(gamma), cos(gamma), 0],
                      [0, 0, 1]])

    return rot_x.dot(rot_y.dot(rot_z))


def single_point_test():
    '''
    论文结果测试对比
    '''
    # N35 NdFeB annular Magnet
    a = 9 * 10**-3                  # half length of the annular magnet (m)
    r_outer = 5.5 * 10**-3          # outer radius (m)
    r_inner = 4.5 * 10**-3          # inner radius (m)
    M = 890000                      # 充磁强度

    annular_model = AnnularMagnetModel(a=a, r_outer=r_outer, r_inner=r_inner, M=M)

    # magnet position in global frame
    pos_gm = np.array([[0.1, 0.2, 0.22]]).T     # 第二种定位模型需要列向量
    alpha = pi/3
    beta = pi/4
    gamma = pi/6

    # i-th sensor position in global frame
    pos_gsi = np.array([[0.128, -0.244, 0.307]]).T  # 第二种定位模型需要列向量

    # 第一种定位模型
    # pos_lsi = (pos_gsi - pos_gm).dot(Rot(alpha, beta, gamma))
    # print(pos_lsi)
    # B1 = Bannular(r_outer, r_inner, pos_lsi[0][0], pos_lsi[0][1], pos_lsi[0][2])
    # print(np.array([B1]).dot(Rot(alpha, beta, gamma).T))

    # 第二种定位模型
    R_gm = Rot(alpha, beta, gamma)
    pos_lsi = np.transpose(R_gm).dot(pos_gsi - pos_gm)
    print(pos_lsi)
    B1 = annular_model.Bannular(pos_lsi[0][0], pos_lsi[1][0], pos_lsi[2][0])
    print(R_gm.dot(np.array([B1]).T))

# row*col = 25*3
sensor_positions = np.array([
	[0.08, 0.08, 0.0005], [0.04, 0.08, 0.0005], [0.0, 0.08, 0.0005], [-0.04, 0.08, 0.0005], [-0.08, 0.08, 0.0005],
	[0.08, 0.04, 0.0005], [0.04, 0.04, 0.0005], [0.0, 0.04, 0.0005], [-0.04, 0.04, 0.0005], [-0.08, 0.04, 0.0005],
    [0.08, 0.00, 0.0005], [0.04, 0.00, 0.0005], [0.0, 0.00, 0.0005], [-0.04, 0.00, 0.0005], [-0.08, 0.00, 0.0005],
    [0.08,-0.04, 0.0005], [0.04,-0.04, 0.0005], [0.0,-0.04, 0.0005], [-0.04,-0.04, 0.0005], [-0.08,-0.04, 0.0005],
    [0.08,-0.08, 0.0005], [0.04,-0.08, 0.0005], [0.0,-0.08, 0.0005], [-0.04,-0.08, 0.0005], [-0.08,-0.08, 0.0005]
])
np.random.seed(10)
offset_arr = np.random.random((25, 3))*0.005
sensor_positions = sensor_positions + offset_arr    # ssj1


def sensor_data(annular_model, Trans_gm, Rot_gm):
    iframe_sensor_data = np.zeros(0, dtype=np.float32)
    Trans_gm = Trans_gm.reshape(3, 1)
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

def point_test():
    a = 9 * 10**-3                  # half length of the annular magnet (m)
    r_outer = 5.5 * 10**-3          # outer radius (m)
    r_inner = 4.5 * 10**-3          # inner radius (m)
    M = 890000

    annular_model = AnnularMagnetModel(a=a, r_outer=r_outer, r_inner=r_inner, M=M)

    pos_pred = np.array([[0.0, 0, 50]])
    quat_pred = [[0, 0, 0.70710678, 0.70710678]]
    pos_true = np.array([[0, 0, 55]])
    quat_true = [[0, 0, 0.70710678, 0.70710678]]

    R_pred = R.from_quat(quat_pred[0])
    R_true = R.from_quat(quat_true[0])
    data_pred = sensor_data(annular_model, pos_pred[0]/1e3, R_pred.as_matrix()) * 1e6
    data_true = sensor_data(annular_model, pos_true[0]/1e3, R_true.as_matrix()) * 1e6
    print("data_pred: \n", data_pred)
    print("data_true: \n", data_true)

def arg_config():
    parser = argparse.ArgumentParser(description='Magnetic data generation for an annular magnet')
    parser.add_argument('--status', type=str, default="cov_sample", help='train or test')
    parser.add_argument('--dataset_dir', type=str, 
                        default="/media/ren3/disk1_ssd/sjsu/dataset/cov_sample", help='save dir')
    return parser.parse_args()

if __name__ == '__main__':
    print("Hello, Python")
    # N35 NdFeB annular Magnet
    a = 10 * 10**-3                  # half length of the annular magnet (m)
    r_outer = 5 * 10**-3          # outer radius (m)
    r_inner = 3.5 * 10**-3          # inner radius (m)
    M = 890000                    # 充磁强度  ssj2 (没有影响)

    # point_test()
    offset_dict = {30: (0, 0),       # center
                   40: (0, 15e-3),   # up
                   50: (0, -15e-3),  # down
                   60: (-15e-3, 0),  # left
                   70: (15e-3, 0),   # right
                   80: (0, 0),       # center
                   90: (0, 15e-3),   # up
                   100: (0, -15e-3)  # down
                   }
    config = arg_config()

    if config.status == "train":
        print("status: train")
        xy_step = 30 * 1e-3            # 30(mm)
        z_step = 10 * 1e-3
        x_range = np.array([-60, 61]) * 1e-3      # -100~100(mm)
        y_range = np.array([-60, 61]) * 1e-3      # -100~100(mm)
        z_range = np.array([30, 124]) * 1e-3      # 30~100(mm)
        rot_step = 90                   # 30 degree
        alpha_range = [-180, 180]       # degree
        beta_range = [-45, 46]          # degree
        gamma_range = [-90, 90]       # degree
    elif config.status == "test":
        print("status: test")
        xy_step = 30 * 1e-3          # 40(mm)
        z_step = 10 * 1e-3
        x_range = np.array([-60, 61]) * 1e-3     # -80~100(mm)
        y_range = np.array([-60, 61]) * 1e-3     # -80~100(mm)
        z_range = np.array([50, 51]) * 1e-3      # 50, 90
        rot_step = 90
        alpha_range = [-180, 180]       # degree
        beta_range = [-80, 81]          # degree
        gamma_range = [-90, 90]       # degree
    elif config.status == 'cov_sample':
        xy_step = 30 * 1e-3          # 40(mm)
        z_step = 10 * 1e-3
        x_range = np.array([0, 1]) * 1e-3     # -80~100(mm)
        y_range = np.array([0, 1]) * 1e-3     # -80~100(mm)
        z_range = np.array([30, 124]) * 1e-3      # 50, 90
        rot_step = 90
        alpha_range = [45, 46]       # degree
        beta_range = [45, 46]          # degree
        gamma_range = [45, 46]       # degree
    else:
        print("Please Check the status")
    x_list = np.arange(x_range[0], x_range[1], xy_step)
    if config.status == "cov_sample":
        x_list = x_list.repeat(100)
    y_list = np.arange(y_range[0], y_range[1], xy_step)
    z_list = np.arange(z_range[0], z_range[1], z_step)
    a_list = np.arange(alpha_range[0], alpha_range[1], rot_step)
    b_list = np.arange(beta_range[0], beta_range[1], rot_step)
    g_list = np.arange(gamma_range[0], gamma_range[1], rot_step)
    total_num = len(x_list)*len(y_list)*len(z_list)*len(a_list)*len(b_list)*len(g_list)
    print("total_num: ", total_num, len(z_list), len(x_list), len(y_list), 
                                    len(a_list), len(b_list), len(g_list))

    annular_model = AnnularMagnetModel(a=a, r_outer=r_outer, r_inner=r_inner, M=M)

    all_sensor_data = np.zeros((0, 82), dtype=np.float32)       # modify 1

    iter = 0
    for z in z_list:
        for x in x_list:
            for y in y_list:
                for alpha in a_list:
                    for beta in b_list:
                        for gamma in g_list:
                            if config.status == "train":
                                # pos_vec = np.array([x, y, z]) + np.array([offset_dict[int(z*1e3)][0], 
                                #                                           offset_dict[int(z*1e3)][1], 
                                #                                           0])
                                pos_vec = np.array([x, y, z])
                            else:
                                pos_vec = np.array([x, y, z])
                            ori_vec = np.array([alpha, beta, gamma])
                            Bt = annular_model.get_Bt()

                            R_gm = R.from_euler('XYZ', [alpha, beta, gamma], degrees=True)
                            magnet_pose = np.append(pos_vec * 1e3, ori_vec)  # unit: m -> mm
                            magnet_prop = np.append(magnet_pose, Bt*1e8)
                            
                            iframe_sensor_data = sensor_data(annular_model, pos_vec, R_gm.as_matrix()) * 1e6        # unit: T -> uT
                            if config.status == "cov_sample":
                                iframe_sensor_data = iframe_sensor_data + (np.random.random(75)*2-1)*0.5
                            iframe_sensor_data = np.append(iframe_sensor_data, magnet_prop)
                            if (iter % 100 == 99) or (iter == 0):
                                print("iter=%d, z=%.4f, x=%.4f, y=%.4f, alpha=%d, beta=%d, gamma=%d\r" 
                                    % (iter, z, x, y, alpha, beta, gamma))
                                print("1-th sensor data: ", iframe_sensor_data[0:3])
                            all_sensor_data = np.append(all_sensor_data, iframe_sensor_data.reshape(1, 82), axis=0)     # modified 3
                            iter += 1

        # save a file at each step on the z axis
        file_name = config.status + ("_%d.txt" % (z*1e3))
        path_name = os.path.join(config.dataset_dir, file_name)
        print("=== 文件路径诊断信息 ===")
        print("配置的数据集目录 (config.dataset_dir):", config.dataset_dir)
        print("生成的文件名 (file_name):", file_name)
        print("拼接后的完整路径 (path_name):", path_name)
        print("此完整路径的绝对路径:", os.path.abspath(path_name))
        print("当前工作目录 (Current Working Directory):", os.getcwd())
        print("脚本文件自身所在目录:", os.path.dirname(os.path.abspath(__file__)))
        print("========================\n")
        print("save path name: ", path_name)
        os.makedirs(os.path.dirname(path_name), exist_ok=True)
        np.savetxt(path_name, all_sensor_data, delimiter=",")
        all_sensor_data = np.zeros((0, 82), dtype=np.float32)       # 重置 modified 4

    print("Finally, all_sensor_data num: ", iter)




