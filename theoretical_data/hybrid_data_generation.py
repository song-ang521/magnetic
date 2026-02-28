'''
The target consists of a annulr magnet with radial magnetization 
and a cylinder magnet with axial magnetization.
'''

import numpy as np
import argparse
import math
import os
from scipy.spatial.transform import Rotation as R
from annular_magnet_model import AnnularMagnetModel
from cylinder_magnet_model import CylinderMagnetModel

# row*col = 25*3
sensor_positions = np.array([
	[0.08, 0.08, 0.0005], [0.04, 0.08, 0.0005], [0.0, 0.08, 0.0005], [-0.04, 0.08, 0.0005], [-0.08, 0.08, 0.0005],
	[0.08, 0.04, 0.0005], [0.04, 0.04, 0.0005], [0.0, 0.04, 0.0005], [-0.04, 0.04, 0.0005], [-0.08, 0.04, 0.0005],
    [0.08, 0.00, 0.0005], [0.04, 0.00, 0.0005], [0.0, 0.00, 0.0005], [-0.04, 0.00, 0.0005], [-0.08, 0.00, 0.0005],
    [0.08,-0.04, 0.0005], [0.04,-0.04, 0.0005], [0.0,-0.04, 0.0005], [-0.04,-0.04, 0.0005], [-0.08,-0.04, 0.0005],
    [0.08,-0.08, 0.0005], [0.04,-0.08, 0.0005], [0.0,-0.08, 0.0005], [-0.04,-0.08, 0.0005], [-0.08,-0.08, 0.0005]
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
                        default="/mnt/disk1_ssd/sjsu/dataset/hybrid_magnet1", help='save dir')
    return parser.parse_args()

if __name__ == "__main__":
    annular_od = 10 * 1e-3     # outer diameter (m)
    annular_id = 7 * 1e-3     # internal diameter (m)
    annular_len = 5 * 1e-3      # height (m)
    cylinder_d = 10 * 1e-3
    cylinder_len = 3 * 1e-3
    offset = 4 * 1e-3           # 
    M = 890000                      # 充磁强度

    # a = 70 * 10**-3                  # half length of the annular magnet (m)
    # r_outer = 5.5 * 10**-3          # outer radius (m)
    # r_inner = 4.5 * 10**-3          # inner radius (m)
    

    # point_test()

    config = arg_config()
    if config.status == "train":
        print("status: train")
        x_range = np.array([0, 1]) * 1e-3      # -100~100(mm)
        y_range = np.array([0, 1]) * 1e-3      # -100~100(mm)
        z_range = np.array([50, 81]) * 1e-3        # 30~100(mm)
        trans_step = 40 * 1e-3            # 30(mm)
        alpha_range = [-90, 90]       # degree
        beta_range = [-80, 80]          # degree
        gamma_range = [-90, 90]       # degree
        rot_step = 10                   # 30 degree
    elif config.status == "test":
        print("status: test")
        x_range = np.array([-75, 76]) * 1e-3     # -80~100(mm)
        y_range = np.array([-75, 76]) * 1e-3     # -80~100(mm)
        z_range = np.array([45, 101]) * 1e-3      # 30~100(mm)
        trans_step = 40 * 1e-3          # 40(mm)
        alpha_range = [-170, 171]       # degree
        beta_range = [-80, 81]          # degree
        gamma_range = [-80, 81]       # degree
        rot_step = 40
    else:
        print("Please Check the status")
    x_list = np.arange(x_range[0], x_range[1], trans_step)
    y_list = np.arange(y_range[0], y_range[1], trans_step)
    z_list = np.arange(z_range[0], z_range[1], trans_step)
    a_list = np.arange(alpha_range[0], alpha_range[1], rot_step)
    b_list = np.arange(beta_range[0], beta_range[1], rot_step)
    g_list = np.arange(gamma_range[0], gamma_range[1], rot_step)
    total_num = len(x_list)*len(y_list)*len(z_list)*len(a_list)*len(b_list)*len(g_list)
    print("total_num: ", total_num, len(z_list), len(x_list), len(y_list), 
                                    len(a_list), len(b_list), len(g_list))

    annular_model = AnnularMagnetModel(a=annular_len/2, r_outer=annular_od/2, r_inner=annular_id/2, M=M)
    cylinder_model = CylinderMagnetModel(sensor_pos=sensor_positions, a=cylinder_len, r=cylinder_d/2, M=M)
    
    # test and verify
    # cylinder_pos = np.array([40, 4, 50]) * 1e-3
    # cylinder_ori = np.array([0, 1, 0])
    # cylinder_magnet_data = cylinder_model.Bcylinder(cylinder_pos, cylinder_ori) * 1e6
    # print("test point: \n", cylinder_magnet_data)

    all_sensor_data = np.zeros((0, 83), dtype=np.float32)

    iter = 0
    for z in z_list:
        for x in x_list:
            for y in y_list:
                for alpha in a_list:
                    for beta in b_list:
                        for gamma in g_list:
                            target_pos = np.array([x, y, z])
                            R_gm = R.from_euler('XYZ', [alpha, beta, gamma], degrees=True)
                            ori_vector = [math.sin(math.radians(alpha)), math.cos(math.radians(alpha)), 
                                          math.sin(math.radians(beta)),
                                          math.sin(math.radians(gamma)), math.cos(math.radians(gamma))]
                            target_pose = np.append(target_pos * 1e3, ori_vector)  # unit: m -> mm
                            
                            # annular magnet (annular magnet center is regarded as the target center)
                            # annular_magnet_data = sensor_data(annular_model, target_pos, R_gm.as_matrix()) * 1e6        # unit: T -> uT
                            cylinder0_ori = R_gm.as_matrix().dot(np.array([[0], [0], [1.0]]))
                            cylinder0_pos = np.array([[x], [y], [z]])
                            annular_magnet_data = cylinder_model.Bcylinder(cylinder0_pos, cylinder0_ori) * 1e6 
                            annular_magnet_data = annular_magnet_data.reshape(-1)                       

                            # cylinder magnet
                            cylinder_ori = R_gm.as_matrix().dot(np.array([[1.0], [0], [0]]))
                            cylinder_pos = R_gm.as_matrix().dot(np.array([[offset], [0], [0]])) + np.array([[x], [y], [z]])
                            cylinder_magnet_data = cylinder_model.Bcylinder(cylinder_pos, cylinder_ori) * 1e6           # unit: T -> uT
                            cylinder_magnet_data = cylinder_magnet_data.reshape(-1)
                            
                            # superposition principle
                            synthetic_magnet_data = annular_magnet_data #+ cylinder_magnet_data
                            iframe_sensor_data = np.append(synthetic_magnet_data, target_pose)
                            if (iter % 100 == 99) or (iter == 0):
                                print("iter=%d, z=%.4f, x=%.4f, y=%.4f, alpha=%d, beta=%d, gamma=%d\r" 
                                    % (iter, z, x, y, alpha, beta, gamma))
                                print("1-th sensor data: ", iframe_sensor_data[0:3])
                            all_sensor_data = np.append(all_sensor_data, iframe_sensor_data.reshape(1, 83), axis=0)
                            iter += 1

        # save a file at each step on the z axis
        file_name = config.status + ("_%d_iter_%d.npy" % (z*1e3, iter))
        path_name = os.path.join(config.dataset_dir, file_name)
        print("save path name: ", path_name)
        np.save(path_name, all_sensor_data)
        all_sensor_data = np.zeros((0, 83), dtype=np.float32)       # 重置

    print("Finally, all_sensor_data num: ", iter)

