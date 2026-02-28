
from matplotlib.pyplot import axis
import numpy as np
import os

def search(dir, word):
    '''
    dir: 待搜索的目录
    word: 需要符合的关键字
    '''
    file_list = []
    for filename in os.listdir(dir):
        fp = os.path.join(dir, filename)
        if os.path.isfile(fp) and word in filename:
            file_list.append(fp)
        elif os.path.isdir(fp):
            search(fp, word)
    return file_list

def get_all_statistic(data):
    sensor_data = data[:, 0:75].ravel()
    print("sensor_data shape: ", sensor_data.shape)

    data_mean = np.mean(sensor_data)
    data_std = np.std(sensor_data)
    return [data_mean, data_std]


def get_separate_statistic(data):

    x_index = slice(0, 75, 3)       # start, stop, step
    y_index = slice(1, 75, 3)
    z_index = slice(2, 75, 3)

    # 将所有x轴数据排成一排
    x_data = data[:, x_index].ravel()      # ravel() 函数只是返回数组的一个视图 (view)
    y_data = data[:, y_index].ravel()
    z_data = data[:, z_index].ravel()
    # print("x_data shape: ", data[:, x_index].shape)
    # x_data = data[x_index].flatten()  #  flatten() 函数会请求分配内存来保存结果
    # y_data = data[y_index].flatten()
    # z_data = data[z_index].flatten()

    x_mean = np.mean(x_data)
    y_mean = np.mean(y_data)
    z_mean = np.mean(z_data)

    x_std = np.std(x_data)
    y_std = np.std(y_data)
    z_std = np.std(z_data)

    return [[x_mean, y_mean, z_mean], [x_std, y_std, z_std]]

def test():
    '''
    因为切片取的是副本，验证算均值的正确性，是否需要进行深度拷贝，结果验证无需深度拷贝
    '''
    arr = np.arange(12).reshape(2, 6)
    print(arr)
    a = arr[:, 0:4:2].ravel()
    b = arr[:, 1:4:2].ravel()
    print("a: \n", a)
    print("b: \n", b)
    a_mean = np.mean(a)
    b_mean = np.mean(b)
    print("a_mean: ", a_mean)
    print("b_mean: ", b_mean)

dataset_dir = "/mnt/disk1_ssd/sjsu/dataset/annular_magnet3"
if __name__ == "__main__":

    file_list = search(dataset_dir, "train")   # train or test
    data_all = np.zeros((0, 82))
    for file_name in file_list:
        data = np.load(file_name)
        data_all = np.append(data_all, data, axis=0)
    print("data_all shape: ", data_all.shape)

    # test()
    all_mean_std = get_all_statistic(data_all)
    print("all statistic: \n", all_mean_std)
    print("separate statistic: \n", get_separate_statistic(data_all))

    # 保存结果
    save_path = os.path.join(dataset_dir, "mean_std.txt")
    np.savetxt(save_path, all_mean_std)

    print("data_all[0, :] \n", data_all[0, :].reshape(1, -1))
    
    