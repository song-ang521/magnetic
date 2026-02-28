
import math
from annular_magnet_model import AnnularMagnetModel
from math import *
import numpy as np
import argparse
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm
from datetime import datetime
import os
    # import cupy as cp
    # np = cp  
    # cp.cuda.Device(0).use()

import matplotlib
import matplotlib.pyplot as plt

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
        a = 12.5 * 10**-3                  # half length of the annular magnet (m)
        r_outer = 9.5 * 10**-3          # outer radius (m)
        r_inner = 6.65 * 10**-3          # inner radius (m)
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
    # sensor_positions = np.array([
    # 	[0.08, 0.08, 0.0005], [0.04, 0.08, 0.0005], [0.0, 0.08, 0.0005], [-0.04, 0.08, 0.0005], [-0.08, 0.08, 0.0005],
    # 	[0.08, 0.04, 0.0005], [0.04, 0.04, 0.0005], [0.0, 0.04, 0.0005], [-0.04, 0.04, 0.0005], [-0.08, 0.04, 0.0005],
    #     [0.08, 0.00, 0.0005], [0.04, 0.00, 0.0005], [0.0, 0.00, 0.0005], [-0.04, 0.00, 0.0005], [-0.08, 0.00, 0.0005],
    #     [0.08,-0.04, 0.0005], [0.04,-0.04, 0.0005], [0.0,-0.04, 0.0005], [-0.04,-0.04, 0.0005], [-0.08,-0.04, 0.0005],
    #     [0.08,-0.08, 0.0005], [0.04,-0.08, 0.0005], [0.0,-0.08, 0.0005], [-0.04,-0.08, 0.0005], [-0.08,-0.08, 0.0005]
    # ])
sensor_positions = np.array([
        [-0.08, 0.08, 0.0005], [-0.04, 0.08, 0.0005], [0.0, 0.08, 0.0005], [0.04, 0.08, 0.0005], [0.08, 0.08, 0.0005],
        [-0.08, 0.04, 0.0005], [-0.04, 0.04, 0.0005], [0.0, 0.04, 0.0005], [0.04, 0.04, 0.0005], [0.08, 0.04, 0.0005],
        [-0.08, 0.00, 0.0005], [-0.04, 0.00, 0.0005], [0.0, 0.00, 0.0005], [0.04, 0.00, 0.0005], [0.08, 0.00, 0.0005],
        [-0.08,-0.04, 0.0005], [-0.04,-0.04, 0.0005], [0.0,-0.04, 0.0005], [0.04,-0.04, 0.0005], [0.08,-0.04, 0.0005],
        [-0.08,-0.08, 0.0005], [-0.04,-0.08, 0.0005], [0.0,-0.08, 0.0005], [0.04,-0.08, 0.0005], [0.08,-0.08, 0.0005]
    ])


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
        a = 12.5 * 10**-3                  # half length of the annular magnet (m)
        r_outer = 9.5 * 10**-3          # outer radius (m)
        r_inner = 6.65 * 10**-3          # inner radius (m)
        M = 890000                      # 充磁强度

        annular_model = AnnularMagnetModel(a=a, r_outer=r_outer, r_inner=r_inner, M=M)

        # 姿态为四元数
        # pos_pred = np.array([[0.0, 0, 50]])
        # quat_pred = [[0, 0, 0.70710678, 0.70710678]]
        # pos_true = np.array([[0, 0, 55]])
        # quat_true = [[0, 0, 0.70710678, 0.70710678]]

        # R_pred = R.from_quat(quat_pred[0])
        # R_true = R.from_quat(quat_true[0])
        # data_pred = sensor_data(annular_model, pos_pred[0]/1e3, R_pred.as_matrix()) * 1e6
        # data_true = sensor_data(annular_model, pos_true[0]/1e3, R_true.as_matrix()) * 1e6
        # print("data_pred: \n", data_pred)
        # print("data_true: \n", data_true)

        # 姿态为m, n, p
        pos = np.array([-30, 45, 103])/1e3        # mm -> m
        m, n, p = 0, -1, 0
        alpha = 0       # atan(-n/p)
        beta = 0       # asin(m)
        gamma = 90
        R_ori = R.from_euler('XYZ', [alpha, beta, gamma], degrees=True)
        data = sensor_data(annular_model, pos, R_ori.as_matrix()) * 1e6
        print("data: \r\n", data)
        print("min, max: ", np.min(data), np.max(data))

        # 显示
        # data_sensor = data.reshape(5, 5, 3).transpose(2, 0, 1)
        # vmin = -70 # np.min(data)
        # vmax = 140 # np.max(data)
        # norm = matplotlib.colors.Normalize(vmin, vmax)
        # plt.figure(figsize=(12, 8))
        # plt.subplot(1, 3, 1)
        # plt.imshow(data_sensor[0], cmap="jet", norm=norm)
        # plt.xticks([]), plt.yticks([]), plt.colorbar(shrink=0.3)
        # plt.subplot(1, 3, 2)
        # plt.imshow(data_sensor[1], cmap="jet", norm=norm)
        # plt.xticks([]), plt.yticks([]), plt.colorbar(shrink=0.3)
        # plt.subplot(1, 3, 3)
        # plt.imshow(data_sensor[2], cmap="jet", norm=norm)
        # plt.xticks([]), plt.yticks([]), plt.colorbar(shrink=0.3)
        
        # plt.show()


def arg_config():
        parser = argparse.ArgumentParser(description='Magnetic data generation for an annular magnet')
        parser.add_argument('--status', type=str, default="point", help='train, test, point')
        parser.add_argument('--dataset_dir', type=str, 
                            default="/home/eea/magnetic_review/theoretical_data/dataset/magnet_19mm", help='save dir')
        return parser.parse_args()

if __name__ == '__main__':
        print("Hello, Python")
        # N35 NdFeB annular Magnet
        a = 12.5* 10**-3                  # half length of the annular magnet (m)
        r_outer = 9.5 * 10**-3          # outer radius (m)
        r_inner = 6.65 * 10**-3          # inner radius (m)
        M = 850000                      # N35充磁强度为890000

        # np.random.seed(10)
        t_start = datetime.now()

        config = arg_config()
        if config.status == "train":
            print("status: train")
            xy_step = 30 * 1e-3            # 30(mm)
            z_step = 30 * 1e-3
            x_range = np.array([-80+xy_step*1e3, 81-xy_step*1e3]) * 1e-3      # -100~100(mm)
            y_range = np.array([-80+xy_step*1e3, 81-xy_step*1e3]) * 1e-3      # -100~100(mm)
            z_range = np.array([20,  160]) * 1e-3        # 30~100(mm)
            rot_step = 30                  # 30 degree
            alpha_range = [-180+rot_step, 181-rot_step]       # degree
            beta_range = [-89+rot_step, 89-rot_step]          # degree (note: including the endpoint)
            gamma_range = [-90+rot_step, 91-rot_step]         # degree
        elif config.status == "test":
            print("status: test")
            xy_step = 30 * 1e-3            # 30(mm)
            z_step = 30 * 1e-3
            x_range = np.array([-80+xy_step*1e3, 81-xy_step*1e3]) * 1e-3      # -100~100(mm)
            y_range = np.array([-80+xy_step*1e3, 81-xy_step*1e3]) * 1e-3      # -100~100(mm)
            z_range = np.array([30,  31]) * 1e-3        # 30~100(mm)
            rot_step = 30                  # 30 degree
            alpha_range = [-180+rot_step, 181-rot_step]       # degree
            beta_range = [-89+rot_step, 89-rot_step]          # degree
            gamma_range = [-90+rot_step, 91-rot_step]         # degrees

            # For the comparision of quat and euler
            # x_range = np.array([0, 1]) * 1e-3      # -100~100(mm)
            # y_range = np.array([0, 1]) * 1e-3      # -100~100(mm)
            # z_range = np.array([50,  51]) * 1e-3        # 30~100(mm)
            # rot_step = 1                   # 30 degree
            # alpha_range = [-180, 180]       # degree
            # beta_range = [0, 1]          # degree
            # gamma_range = [0, 1]         # degree
        else:
            print("point test")
            point_test()
            exit()

        x_list = np.arange(x_range[0], x_range[1], xy_step)
        y_list = np.arange(y_range[0], y_range[1], xy_step)
        z_list = np.arange(z_range[0], z_range[1], z_step)
        a_list = np.arange(alpha_range[0], alpha_range[1], rot_step)
        # b_list = np.arange(beta_range[0], beta_range[1], rot_step)
        b_num = math.ceil((beta_range[1] - beta_range[0])/rot_step + 1)
        b_list = np.linspace(beta_range[0], beta_range[1], num=b_num, endpoint=True)    # including the endpoint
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
                                # add random offset on x, y, z and alpha, beta, gamma
                                pos_vec = np.array([x, y, z]) + (np.random.random(3)*2-1)*np.array([xy_step, xy_step, z_step])   # Warning
                                ori_vec = np.array([alpha, beta, gamma]) + (np.random.random(3)*2-1)*rot_step
                                M_temp = M + np.random.random()*M*0.3       # N35 - N52
                                annular_model.set_M(M_temp)
                                Bt = annular_model.get_Bt()

                                R_gm = R.from_euler('XYZ', ori_vec, degrees=True)
                                # R_gm = R.from_euler('XYZ', cp.asnumpy(ori_vec), degrees=True).as_matrix()
                                # #重新转会GPU训练
                                # R_gm = cp.array(R_gm)
                                magnet_pose = np.append(pos_vec * 1e3, ori_vec)  # unit: m -> mm
                                magnet_pose = np.append(magnet_pose, Bt*1e8)
                                
                                iframe_sensor_data = sensor_data(annular_model, pos_vec, R_gm.as_matrix()) * 1e6        # unit: T -> uT
                                iframe_sensor_data = np.append(iframe_sensor_data, magnet_pose)
                                if (iter % 100 == 99) or (iter == 0):
                                    t_end = datetime.now()
                                    print(t_end-t_start, end=', ')
                                    print("rate=%f, z=%.4f, x=%.4f, y=%.4f, alpha=%d, beta=%d, gamma=%d\r" 
                                        % (iter/total_num*100, pos_vec[2], pos_vec[0], pos_vec[1], ori_vec[0], ori_vec[1], ori_vec[2]))
                                    print("1-th sensor data: ", iframe_sensor_data[0:3])
                                all_sensor_data = np.append(all_sensor_data, iframe_sensor_data.reshape(1, 82), axis=0)     # modified 3
                                iter += 1

            # save a file at each step on the z axis
            file_name = config.status + ("_%d_iter_%d.npy" % (z*1e3, iter))
            path_name = os.path.join(config.dataset_dir, file_name)
            print("save path name: ", path_name)
            np.save(path_name, all_sensor_data)
            # np.save(path_name, cp.asnumpy(all_sensor_data[:batch_idx]))
            all_sensor_data = np.zeros((0, 82), dtype=np.float32)       # 重置 modified 4

        print("Finally, all_sensor_data num: ", iter)

