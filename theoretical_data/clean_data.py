import os
import numpy as np
import random

def clean_data():
    '''
    remove the data when beta angel equal to 90 or -90 degree
    '''
    load_dir = "/media/ren3/disk1_ssd/sjsu/dataset/real_magnet0"
    save_dir = "/media/ren3/disk1_ssd/sjsu/dataset/real_magnet2"

    file_name = "train_83.txt"

    raw_data = np.loadtxt(os.path.join(load_dir, file_name), delimiter=",")

    idx1 = np.where((raw_data[:, 75]==0)&(raw_data[:, 76]==-60))[0]
    idx2 = np.where((raw_data[:, 75]==0)&(raw_data[:, 76]==-30))[0]
    idx3 = np.where((raw_data[:, 75]==0)&(raw_data[:, 76]== 30))[0]
    idx4 = np.where((raw_data[:, 75]==0)&(raw_data[:, 76]== 60))[0]
    idx = np.concatenate((idx1, idx2, idx3, idx4))

    clean_data = np.delete(raw_data, idx, axis=0)
    print(clean_data.shape[0])
    np.savetxt(os.path.join(save_dir, file_name), clean_data, delimiter=',')

def split_data():
    '''
    每个高度的样本中, 随机抽取60% sample用于训练, 剩余40% sample用于精度测试
    每个样本重复采10次, 10个样本通过取平均, 合成1个样本
    '''
    load_dir = "/media/ren3/disk1_ssd/sjsu/dataset/real_magnet1"
    save_dir = "/media/ren3/disk1_ssd/sjsu/dataset/real_magnet2"
    # file_list = ["train_33.txt", "train_43.txt", "train_53.txt", "train_63.txt", "train_73.txt", 
    #             "train_83.txt", "train_93.txt", "train_103.txt", "train_113.txt", "train_123.txt"]
    file_list = ["train_133.txt", "train_143.txt", "train_153.txt"]

    for file_name in file_list:
        data = np.loadtxt(os.path.join(load_dir, file_name), delimiter=",")
        row_all = np.arange(0, data.shape[0]/10, dtype=int)
        print("row_all: ", len(row_all))

        k = int(len(row_all)*0.6)   # 60% sample用于训练，40% sample用于测试
        row_train = random.sample(list(row_all), k=k)   # 从row_all不重复抽样k个
        row_test = list(filter(lambda x: x not in row_train, row_all))
        # print(len(row_train), np.sort(row_train))
        # print(len(row_test), np.sort(row_test))

        train_data = np.zeros((0, data.shape[1]))
        for row in row_train:
            temp_data = data[row*10:row*10+10, :]
            temp_data = np.mean(temp_data, axis=0).reshape(-1, data.shape[1])   # 10个取均值
            train_data = np.append(train_data, temp_data, axis=0)
        
        test_data = np.zeros((0, data.shape[1]))
        for row in row_test:
            temp_data = data[row*10:row*10+10, :]
            temp_data = np.mean(temp_data, axis=0).reshape(-1, data.shape[1])
            test_data = np.append(test_data, temp_data, axis=0)

        train_file_name = os.path.join(save_dir, file_name)
        test_file_name = os.path.join(save_dir, file_name.replace("train", "test"))
        np.savetxt(train_file_name, train_data, delimiter=",")
        np.savetxt(test_file_name, test_data, delimiter=",")

def split_data2():
    '''
    每个高度的样本中, 随机抽取60% sample用于训练, 剩余40% sample用于精度测试
    仿真(每个样本只有1次)
    '''
    load_dir = "/media/ren3/disk1_ssd/sjsu/dataset/annular_magnet6"
    save_dir = "/media/ren3/disk1_ssd/sjsu/dataset/annular_magnet7"
    file_list = ["train_33.txt", "train_43.txt", "train_53.txt", "train_63.txt", "train_73.txt", 
                "train_83.txt", "train_93.txt", "train_103.txt", "train_113.txt", "train_123.txt"]

    for file_name in file_list:
        data = np.loadtxt(os.path.join(load_dir, file_name), delimiter=",")
        row_all = np.arange(0, data.shape[0], dtype=int)
        print("row_all: ", len(row_all))

        k = int(len(row_all)*0.6)   # 60% sample用于训练，40% sample用于测试
        row_train = random.sample(list(row_all), k=k)   # 从row_all不重复抽样k个
        row_test = list(filter(lambda x: x not in row_train, row_all))
        # print(len(row_train), np.sort(row_train))
        # print(len(row_test), np.sort(row_test))

        train_data = np.zeros((0, data.shape[1]))
        for row in row_train:
            temp_data = data[row:row+1, :]
            temp_data = np.mean(temp_data, axis=0).reshape(-1, data.shape[1])   # 10个取均值
            train_data = np.append(train_data, temp_data, axis=0)
        
        test_data = np.zeros((0, data.shape[1]))
        for row in row_test:
            temp_data = data[row:row+1, :]
            temp_data = np.mean(temp_data, axis=0).reshape(-1, data.shape[1])
            test_data = np.append(test_data, temp_data, axis=0)

        train_file_name = os.path.join(save_dir, file_name)
        test_file_name = os.path.join(save_dir, file_name.replace("train", "test"))
        np.savetxt(train_file_name, train_data, delimiter=",")
        np.savetxt(test_file_name, test_data, delimiter=",")

if __name__ == "__main__":
    # clean_data()
    split_data()
    # split_data2()
