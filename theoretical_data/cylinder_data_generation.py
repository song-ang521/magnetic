from math import *
import numpy as np
import pandas as pd
import random
import argparse
import os
from cylinder_magnet_model import CylinderMagnetModel



# Bt = 1.72*1e-7        # N52磁铁
Bt = 8.105*1e-8       # N35磁铁

# sensor_positions = np.array([
# 	[0.06746, -0.06744, 0.0005],   [0, -0.06744, 0.0005],  [-0.06777, -0.06744, 0.0005],
# 	[0.06746, 0.0,		0.0005],   [0, 0.0,	     0.0005],  [-0.06777, 0.0,		0.0005],
# 	[0.06746, 0.06741,	0.0005],   [0, 0.06741,  0.0005],  [-0.06777, 0.06741,	0.0005]
# ])
sensor_positions = np.array([
	[0.08, 0.08, 0.0005], [0.04, 0.08, 0.0005], [0.0, 0.08, 0.0005], [-0.04, 0.08, 0.0005], [-0.08, 0.08, 0.0005],
	[0.08, 0.04, 0.0005], [0.04, 0.04, 0.0005], [0.0, 0.04, 0.0005], [-0.04, 0.04, 0.0005], [-0.08, 0.04, 0.0005],
    [0.08, 0.00, 0.0005], [0.04, 0.00, 0.0005], [0.0, 0.00, 0.0005], [-0.04, 0.00, 0.0005], [-0.08, 0.00, 0.0005],
    [0.08,-0.04, 0.0005], [0.04,-0.04, 0.0005], [0.0,-0.04, 0.0005], [-0.04,-0.04, 0.0005], [-0.08,-0.04, 0.0005],
    [0.08,-0.08, 0.0005], [0.04,-0.08, 0.0005], [0.0,-0.08, 0.0005], [-0.04,-0.08, 0.0005], [-0.08,-0.08, 0.0005]
])


def del_file(filepath):
    """
    删除某一目录下的所有文件或文件夹
    :param filepath: 路径
    :return:
    """
    del_list = os.listdir(filepath)
    for f in del_list:
        file_path = os.path.join(filepath, f)
        if os.path.isfile(file_path):
            os.remove(file_path)
        elif os.path.isdir(file_path):
            shutil.rmtree(file_path)


def euler_to_vector(alpha, beta):
    alpha = radians(alpha)
    beta = radians(beta)
    m = sin(beta)
    n = -sin(alpha)*cos(beta)
    p = cos(alpha)*cos(beta)
    return [m, n, p]

def arg_config():
    parser = argparse.ArgumentParser(description='姓名')
    parser.add_argument('--status', type=str, default="train", help='train or test')
    parser.add_argument('--dataset_dir', type=str, 
                        default="/mnt/disk1_ssd/sjsu/dataset/cylinder_magnet4", help='save dir')
    return parser.parse_args()


if __name__ == '__main__':
    
    cfg = arg_config()

    if cfg.status == "train":
        print("status: train")
        x_range = np.array([-80, 81]) * 1e-3      # -100~100(mm)
        y_range = np.array([-80, 81]) * 1e-3      # -100~100(mm)
        z_range = np.array([30, 101]) * 1e-3        # 30~100(mm)
        trans_step = 20 * 1e-3            # 30(mm)
        alpha_range = [-180, 180]       # degree
        beta_range = [-90, 90]          # degree
        rot_step = 20                 # 30 degree
    elif cfg.status == "test":
        print("status: test")
        x_range = np.array([-75, 76]) * 1e-3      # -100~100(mm)
        y_range = np.array([-75, 76]) * 1e-3      # -100~100(mm)
        z_range = np.array([35, 96]) * 1e-3        # 30~100(mm)
        trans_step = 30 * 1e-3            # 30(mm)
        alpha_range = [-175, 176]       # degree
        beta_range = [-85, 86]          # degree
        rot_step = 30                 # 30 degree
    else:
        pass
    x_list = np.arange(x_range[0], x_range[1], trans_step)
    y_list = np.arange(y_range[0], y_range[1], trans_step)
    z_list = np.arange(z_range[0], z_range[1], trans_step)
    a_list = np.arange(alpha_range[0], alpha_range[1], rot_step)
    b_list = np.arange(beta_range[0], beta_range[1], rot_step)

    print("total number: ", len(x_list)*len(y_list)*len(z_list)*len(a_list)*len(b_list))
    print("z=%d, x=%d, y=%d, alpha=%d, beta=%d" % (len(z_list), len(x_list), len(y_list), len(a_list), len(b_list)))
    cylinder_model = CylinderMagnetModel(sensor_pos=sensor_positions)

    # print(euler_to_vector(0, 180))
    all_sensor_data = np.zeros((0, 82), dtype=np.float32)
    iter = 0
    for z in z_list:
        for x in x_list:
            for y in y_list:
                for alpha in a_list:
                    for beta in b_list:
                        magnet_ori = euler_to_vector(alpha, beta)
                        magnet_pos = np.array([x, y, z])

                        iframe_sensor_data = cylinder_model.Bcylinder(magnet_pos, magnet_ori) * 1e6   # unit: T -> uT
                        iframe_sensor_data = np.append(iframe_sensor_data, magnet_pos*1e3)  # m->mm
                        iframe_sensor_data = np.append(iframe_sensor_data, np.append(magnet_ori, 0))  # 81->82
                        all_sensor_data = np.append(all_sensor_data, iframe_sensor_data.reshape(1, 82), axis=0)
                        iter += 1
        file_name = cfg.status + ("_%d_iter_%d.npy" % (z*1e3, iter))
        path_name = os.path.join(cfg.dataset_dir, file_name)
        print("save path name: ", path_name)
        np.save(path_name, all_sensor_data)
        print(all_sensor_data[0])
        print(all_sensor_data.shape)
        all_sensor_data = np.zeros((0, 82), dtype=np.float32)       # 重置