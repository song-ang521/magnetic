import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
import os
import time

def get_statistics(data_sensor):
    sensor_data = data_sensor.ravel()
    data_mean = np.mean(sensor_data)
    data_std = np.std(sensor_data)

    return data_mean, data_std

def cubic_root(data_sensor):
    data_sensor = np.cbrt(data_sensor)
    return data_sensor
    # return data**(1/3)

def filter_saturation(data_sensor, threshold=1250):
    data_sensor1 = np.where(data_sensor<=threshold, data_sensor, threshold)
    data_sensor2 = np.where(data_sensor1>=-threshold, data_sensor1, -threshold)
    return data_sensor2


# data_mean = 1.3661659731355587
# data_std = 172.68784115128997
# data_mean = 1.4915280443754209
# data_std = 91.10925114665301
class MagneticDataset2D(Dataset):
    def __init__(self, dir_path, key_word, data_cali=False, resize=None, filter_satur=False) -> None:
        super().__init__()
        # 数据加载及预处理
        file_list = self.search(dir_path, key_word)
        file_list.sort()
        data_all = np.zeros((0, 82))        # 3 pos + 3 euler angle + 1 bt
        for file_name in file_list:
            # 1-compatible with .npy and txt files
            if file_name.endswith(".npy"):
                data = np.load(file_name)
            else:
                data = np.loadtxt(file_name, delimiter=',')

            # 2-compatible with 81 and 82 cols
            if data.shape[1] == 81:
                print("[Warning] extend col dim of data from 81 to 82")
                data_ext = np.zeros((data.shape[0], 1))
                data = np.append(data, data_ext, axis=1)
            elif data.shape[1] == 75:   # for interference
                print("[Warning] extend col dim of data from 75 to 82")
                data_ext = np.zeros((data.shape[0], 7))
                data = np.append(data, data_ext, axis=1)
            data_all = np.append(data_all, data, axis=0)
        print("data_all shape: ", data_all.shape)
        data_sensor = data_all[:, 0:75]
        data_prop = data_all[:, 75:]
        # data_sensor = cubic_root(data_sensor)
        # data_mean, data_std = get_statistics(data_sensor)
        # print("data_mean=%.3f, data_std=%.3f" % (data_mean, data_std))
        # data_sensor = (data_sensor - data_mean) / data_std
        if filter_satur:
            data_sensor = filter_saturation(data_sensor)
        data_sensor = data_sensor.reshape(-1, 5, 5, 3).transpose(0, 3, 1, 2)

        self.data_cali = torch.tensor(data_cali, dtype=torch.bool)
        if resize is None:
            self.resize = None
        else:
            self.resize = transforms.Resize(resize)     # for resnet inputs
        
        # 相关变量初始化
        self.len = data_all.shape[0]
        # self.len = 100
        self.data_sensor = torch.from_numpy(data_sensor).float()
        self.data_prop = torch.from_numpy(data_prop).float()     # pose+Bt -> property
        print("data_sensor shape", self.data_sensor.shape)
        print("*"*40)
        # time.sleep(2)
        # input("Press Enter to continue...")
    
    def __getitem__(self, index):
        if self.resize is None:
            return self.data_cali, self.data_sensor[index], self.data_prop[index]
        else:
            return self.data_cali, self.resize(self.data_sensor[index]), self.data_prop[index]

    def __len__(self):
        return self.len

    def search(self, dir, word):
        file_list = []
        for filename in os.listdir(dir):
            fp = os.path.join(dir, filename)
            if os.path.isfile(fp) and word in filename:
                file_list.append(fp)
            elif os.path.isdir(fp):
                # search(fp, word)
                print("Warning..., it has subdirectory in ", dir)
        return file_list

class MagneticDataset1D(Dataset):
    def __init__(self, dir_path, key_word) -> None:
        super().__init__()
        
        file_list = self.search(dir_path, key_word)
        file_list.sort()
        data_all = np.zeros((0, 82))
        for file_name in file_list:
            # 1-compatible with .npy and txt files
            if file_name.endswith(".npy"):
                data = np.load(file_name)
            else:
                data = np.loadtxt(file_name, delimiter=',')

            # 2-compatible with 81 and 82 cols
            if data.shape[1] == 81:
                print("[Warning] extend col dim of data from 81 to 82")
                data_ext = np.zeros((data.shape[0], 1))
                data = np.append(data, data_ext, axis=1)
            data_all = np.append(data_all, data, axis=0)
        print("data_all shape: ", data_all.shape)
        data_mean, data_std = get_statistics(data_all)
        print("data_mean=%.3f, data_std=%.3f" % (data_mean, data_std))
        data_sensor = data_all[:, 0:75]
        # data_sensor = (data_sensor - data_mean) / data_std

        # 相关变量初始化
        self.len = data_all.shape[0]
        # self.len = 400
        self.data_sensor = torch.from_numpy(data_sensor).float()
        self.data_pose = torch.from_numpy(data_all[:, 75:]).float()
        print("data_sensor shape", self.data_sensor.shape)
        print("*"*40)
        # input("Press Enter to continue...")
    
    def __getitem__(self, index):
        return self.data_sensor[index], self.data_pose[index]

    def __len__(self):
        return self.len

    def search(self, dir, word):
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
    a = np.random.randint(-5, 5, (5, 5))
    print(a)

    b = filter_saturation(a, threshold=3)
    print(b)
