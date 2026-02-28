import numpy as np
from scipy.spatial.transform import Rotation as R
import os

dir_path = "/mnt/disk1_ssd/sjsu/dataset/annular_magnet3"

def search(dir, word):
    '''
    在指定目录dir下, 查找符合关键字word的文件
    '''
    file_list = []
    for filename in os.listdir(dir):
        fp = os.path.join(dir, filename)
        if os.path.isfile(fp) and word in filename:
            file_list.append(fp)
        elif os.path.isdir(fp):
            # search(fp, word)
            print("Warning..., it has subdirectory in ", dir)
    return file_list

if __name__ == "__main__":
    file_list = search(dir_path, "train")
    data = np.load(file_list[0])
    quat_pose = data[0:100, -4:]
    print(quat_pose)
    R_gm = R.from_quat(quat_pose)
    euler_pose = R_gm.as_euler("XYZ", degrees=True)
    print("**"*30)
    print(euler_pose)

    data_sensor = data[:, 0:75].reshape(-1, 5, 5, 3).transpose(0, 3, 1, 2)
    print(data_sensor[2])
    print(data_sensor[9])