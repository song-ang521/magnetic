'''
生成为测试gamma角定位性能的数据
'''
import math
from annular_magnet_model import AnnularMagnetModel
from math import *
import numpy as np
import argparse
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm
from datetime import datetime
import os


# sensor_positions = np.array([
# 	[0.08, 0.08, 0.0005], [0.04, 0.08, 0.0005], [0.0, 0.08, 0.0005], [-0.04, 0.08, 0.0005], [-0.08, 0.08, 0.0005],
# 	[0.08, 0.04, 0.0005], [0.04, 0.04, 0.0005], [0.0, 0.04, 0.0005], [-0.04, 0.04, 0.0005], [-0.08, 0.04, 0.0005],
#     [0.08, 0.00, 0.0005], [0.04, 0.00, 0.0005], [0.0, 0.00, 0.0005], [-0.04, 0.00, 0.0005], [-0.08, 0.00, 0.0005],
#     [0.08,-0.04, 0.0005], [0.04,-0.04, 0.0005], [0.0,-0.04, 0.0005], [-0.04,-0.04, 0.0005], [-0.08,-0.04, 0.0005],
#     [0.08,-0.08, 0.0005], [0.04,-0.08, 0.0005], [0.0,-0.08, 0.0005], [-0.04,-0.08, 0.0005], [-0.08,-0.08, 0.0005]
# ])
# space = 0.04      # 0.04->40 mm
# sensor_positions = np.array([
# 	[0.0+space*2, 0.0+space*2, 0.0005], [0.0+space*1, 0.0+space*2, 0.0005], [0.0+space*0, 0.0+space*2, 0.0005], [0.0-space*1, 0.0+space*2, 0.0005], [0.0-space*2, 0.0+space*2, 0.0005],
# 	[0.0+space*2, 0.0+space*1, 0.0005], [0.0+space*1, 0.0+space*1, 0.0005], [0.0+space*0, 0.0+space*1, 0.0005], [0.0-space*1, 0.0+space*1, 0.0005], [0.0-space*2, 0.0+space*1, 0.0005],
#     [0.0+space*2, 0.0+space*0, 0.0005], [0.0+space*1, 0.0+space*0, 0.0005], [0.0+space*0, 0.0+space*0, 0.0005], [0.0-space*1, 0.0+space*0, 0.0005], [0.0-space*2, 0.0+space*0, 0.0005],
#     [0.0+space*2, 0.0-space*1, 0.0005], [0.0+space*1, 0.0-space*1, 0.0005], [0.0+space*0, 0.0-space*1, 0.0005], [0.0-space*1, 0.0-space*1, 0.0005], [0.0-space*2, 0.0-space*1, 0.0005],
#     [0.0+space*2, 0.0-space*2, 0.0005], [0.0+space*1, 0.0-space*2, 0.0005], [0.0+space*0, 0.0-space*2, 0.0005], [0.0-space*1, 0.0-space*2, 0.0005], [0.0-space*2, 0.0-space*2, 0.0005]
# ])

c1_offset = 0.10
c2_offset = 0.05
sensor_positions = np.array([
	[0.08, 0.08, 0.0005+c1_offset], [0.04, 0.08, 0.0005+c2_offset], [0.0, 0.08, 0.0005], [-0.04, 0.08, 0.0005+c2_offset], [-0.08, 0.08, 0.0005+c1_offset],
	[0.08, 0.04, 0.0005+c2_offset], [0.04, 0.04, 0.0005], [0.0, 0.04, 0.0005], [-0.04, 0.04, 0.0005], [-0.08, 0.04, 0.0005+c2_offset],
    [0.08, 0.00, 0.0005], [0.04, 0.00, 0.0005], [0.0, 0.00, 0.0005], [-0.04, 0.00, 0.0005], [-0.08, 0.00, 0.0005],
    [0.08,-0.04, 0.0005+c2_offset], [0.04,-0.04, 0.0005], [0.0,-0.04, 0.0005], [-0.04,-0.04, 0.0005], [-0.08,-0.04, 0.0005+c2_offset],
    [0.08,-0.08, 0.0005+c1_offset], [0.04,-0.08, 0.0005+c2_offset], [0.0,-0.08, 0.0005], [-0.04,-0.08, 0.0005+c2_offset], [-0.08,-0.08, 0.0005+c1_offset]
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


def arg_config():
    parser = argparse.ArgumentParser(description='Magnetic data generation for an annular magnet')
    parser.add_argument('--status', type=str, default="train", help='train or test')
    parser.add_argument('--dataset_dir', type=str, 
                        default="/media/ren3/disk1_ssd/sjsu/dataset/gamma_test/space_100", help='save dir')
    parser.add_argument('--height', type=int, default=30)
    return parser.parse_args()

if __name__ == '__main__':
    print("Hello, Python")
    # N35 NdFeB annular Magnet
    a = 10 * 10**-3                  # half length of the annular magnet (m)
    r_outer = 5 * 10**-3          # outer radius (m)
    r_inner = 3.5 * 10**-3          # inner radius (m)
    M = 850000                      # N35充磁强度为890000

    # np.random.seed(10)
    t_start = datetime.now()

    config = arg_config()
    print("height=", config.height)
    if config.status == "train":
        print("status: train")
        xy_step = 10 * 1e-3            # 30(mm)
        z_step = 10 * 1e-3
        x_range = np.array([-30+xy_step*1e3, 31-xy_step*1e3]) * 1e-3      # -100~100(mm)
        y_range = np.array([-30+xy_step*1e3, 31-xy_step*1e3]) * 1e-3      # -100~100(mm)
        z_range = np.array([config.height,  config.height+1]) * 1e-3        # 30~100(mm)
        rot_step = 12                   # 30 degree
        alpha_range = [-180+rot_step, 181-rot_step]       # degree
        beta_range = [-78+rot_step, 79-rot_step]          # degree (note: including the endpoint)
        gamma_range = [-90+rot_step, 91-rot_step]         # degree
    elif config.status == "test":
        print("status: test")
        xy_step = 15 * 1e-3            # 30(mm)
        z_step = 10 * 1e-3
        x_range = np.array([-30+xy_step*1e3, 31-xy_step*1e3]) * 1e-3      # -100~100(mm)
        y_range = np.array([-30+xy_step*1e3, 31-xy_step*1e3]) * 1e-3      # -100~100(mm)
        z_range = np.array([30,  101]) * 1e-3        # 30~100(mm)
        rot_step = 20                   # 30 degree
        alpha_range = [-180+rot_step, 181-rot_step]       # degree
        beta_range = [-78+rot_step, 79-rot_step]          # degree
        gamma_range = [-90+rot_step, 91-rot_step]         # degrees
    else:
        print("point test")
        exit()

    x_list = np.arange(x_range[0], x_range[1], xy_step)
    y_list = np.arange(y_range[0], y_range[1], xy_step)
    z_list = np.arange(z_range[0], z_range[1], z_step)
    a_list = np.arange(alpha_range[0], alpha_range[1], rot_step)
    b_list = np.arange(beta_range[0], beta_range[1], rot_step)
    # b_num = math.ceil((beta_range[1] - beta_range[0])/rot_step + 1)
    # b_list = np.linspace(beta_range[0], beta_range[1], num=b_num, endpoint=True)    # including the endpoint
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
        all_sensor_data = np.zeros((0, 82), dtype=np.float32)       # 重置 modified 4

    print("Finally, all_sensor_data num: ", iter)

