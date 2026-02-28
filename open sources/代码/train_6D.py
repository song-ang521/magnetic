import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
import torch
import torch.nn as nn
import numpy as np
from data_loader import MagneticDataset2D
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from scipy.spatial.transform import Rotation as R

import argparse
from typing import Tuple
from model import CNNModel6D, ResNet12, ResNet10
from losses6D import LossNaive6D
from utils.metric import get_euler6_error
from utils.layer_op import transfer_model, freeze_by_names, print_paras



def correct_data_units(data_prop):
    #修正数据单位：毫米→米，角度→弧度
    # 创建数据副本避免修改原始数据
    corrected_data = data_prop.clone()
    # 位置单位修正：毫米 → 米
    corrected_data[:, 0:3] = corrected_data[:, 0:3] / 1000.0
    #张量切片操作，: 表示选取所有行，0:3 表示选取第 0、1、2 列（对应 X/Y/Z 三个位置维度），顾头不顾尾
    # 方向单位修正：角度 → 弧度
    corrected_data[:, 3:6] = torch.deg2rad(corrected_data[:, 3:6])#调用torch内置函数，将角度（deg#）换成弧度（rad）
    return corrected_data


def save_model(path, model_type, epoch, network, optimizer):
    # network：训练好的深度学习网络实例，包含了很多参数。
    model_path = os.path.join(path, "best_%s_model.pt" % model_type)
    if not os.path.isdir(path):#如果路径不存在
        os.makedirs(path)#创建
    state_dict = {
        "model_state_dict": network.state_dict(),#仅保存网络的可学习参数（权重 / 偏置），而非整个网络实例
        "epoch": epoch,
        "optimizer_state_dict": optimizer.state_dict(),
        #保存优化器的状态（如学习率、动量、参数更新轨迹），断点续训时能延续之前的优化状态，避免从头开始
    }
    torch.save(state_dict, model_path)#保存数据路径和模型的保存路径，默认保存成.pt的形式
    print(f"Model saved to {model_path}")

dataset_dir = "/home/eea/magnetic_20260226/theoretical_data/dataset/magnet_19mm"
train_dataset = MagneticDataset2D(dir_path=dataset_dir, key_word="train", data_cali=False)
train_loader = DataLoader(dataset=train_dataset, batch_size=2048, shuffle=True, num_workers=16)
test_dataset = MagneticDataset2D(dir_path=dataset_dir, key_word="test", data_cali=False)    # , resize=(8, 8)
test_loader = DataLoader(dataset=test_dataset, batch_size=1024, shuffle=False, num_workers=16)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
freeze_layer = False
# model = CNNModel6D(fixed_weight=False)
model = ResNet10(freeze_layer)
model.to(device)            

# transfer pretrained model weight
# freeze the model weight
model_dict = model.state_dict()#

pre_model_path = "./results/magnet_19mm/best_test_model.pt"#读取已经训练好的模型
# 创建结果目录（如果不存在）
os.makedirs(os.path.dirname(pre_model_path), exist_ok=True)
if os.path.exists(pre_model_path):
    try:
        model = transfer_model(pre_model_path, model, device)
        print("✅ 预训练模型加载成功")
    except Exception as e:
        print(f"❌ 预训练模型加载失败: {e}")
        print("🔄 使用随机初始化从头训练")
        # 定义通用权重初始化函数
        def init_weights(m):
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        model.apply(init_weights)
        print("✅ 模型参数初始化完成")
else:
    print("未找到预训练模型，从头开始训练")
    # 定义通用权重初始化函数
    def init_weights(m):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    # 应用初始化到所有相关层
    model.apply(init_weights)
    print("✅ 模型参数初始化完成")

if freeze_layer:
    freeze_by_names(model, ('conv1', 'bn1', 'layer1', 'layer2', 'layer3',
                            'fc_pos', 'fc_ori1', 'fc_ori2', 'fc_ori3', 'fc_bt'))

learn_beta = False#默认不学习beta  beta为固定超参数。
criterion = LossNaive6D(learn_beta = learn_beta)
criterion = criterion.to(device)
if learn_beta:
    optimizer = optim.SGD([{'params': model.parameters()},
                           {'params': [criterion.sx, criterion.sq]}], lr=0.0001, momentum=0.1)
else:
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=0.0001,
                            weight_decay=0.005)

num_epochs = 200
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)


n_iter = 0
def train(epoch):
    global n_iter
    running_loss = 0.0
    running_loss_x = 0.0
    running_loss_alpha = 0.0
    running_loss_beta = 0.0
    running_loss_gamma = 0.0
    cnt = 100
    model.train()
    for batch_idx, data in enumerate(train_loader, 0):
        data_cali, data_sensor, data_prop = data
        data_cali, data_sensor = data_cali.to(device), data_sensor.to(device)
        data_prop = data_prop.to(device)

        # ========== 在此处插入数据单位修正代码 ==========
        data_prop = correct_data_units(data_prop)
        # ==============================================

        # 数据预处理
        pos_true = data_prop[:, 0:3]
        ori_temp = data_prop[:, 3:6]

        cali_flag = torch.tensor([False]).to(device)  # 创建禁用标志

        # data pre_process
        pos_true = data_prop[:, 0:3]            # unit: mm
        ori_temp = torch.deg2rad(data_prop[:, 3:6])             # quat alpha 3:5, beta 5, gamma 6:
        ori_true = torch.cat((torch.sin(ori_temp[:, 0]).reshape(-1, 1), torch.cos(ori_temp[:, 0]).reshape(-1, 1), 
                             torch.sin(ori_temp[:, 1]).reshape(-1, 1), torch.cos(ori_temp[:, 1]).reshape(-1, 1), 
                             torch.sin(2*ori_temp[:, 2]).reshape(-1, 1), torch.cos(2*ori_temp[:, 2]).reshape(-1, 1)), axis=1)
        bt_true = data_prop[:, 6].reshape(-1, 1)

        optimizer.zero_grad()


        # forward + backward + update
        data_noise = data_sensor + torch.rand_like(data_sensor)    # 加噪声
        pos_pred, ori_pred, bt_pred = model((cali_flag, data_sensor))
        # pos_pred, ori_pred, bt_pred = model((data_cali, data_sensor))
        loss, loss_x, loss_alpha, loss_beta, loss_gamma = criterion(pos_pred, ori_pred, bt_pred,
                                                                    pos_true, ori_true, bt_true)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        running_loss_x += loss_x
        running_loss_alpha += loss_alpha
        running_loss_beta += loss_beta
        running_loss_gamma += loss_gamma
        if batch_idx % cnt == cnt-1:
            print('[%d, %5d] loss: %.3f, loss_x: %.3f, loss_alpha: %.3f, loss_beta: %.3f, loss_gamma: %.3f' % 
                (epoch + 1, batch_idx + 1, running_loss/cnt, running_loss_x/cnt, 
                                           running_loss_alpha/cnt, running_loss_beta/cnt, running_loss_gamma/cnt))
            # summary_writer.add_scalar('loss/overall_loss', running_loss/cnt, n_iter)
            # summary_writer.add_scalar('loss/position_loss', running_loss_x/cnt, n_iter)
            # summary_writer.add_scalar('loss/rotation_loss', running_loss_q/cnt, n_iter)
            running_loss = 0.0
            running_loss_x = 0.0
            running_loss_alpha = 0.0
            running_loss_beta = 0.0
            running_loss_gamma = 0.0
            n_iter += 1

best_test_error = np.inf
def test(epoch):
    global best_test_error
    pos_error_arr = np.zeros(0)
    rot_error_arr = np.zeros((0, 3))
    bt_error_arr = np.zeros(0)
    ori_true_arr = np.zeros((0, 6))
    ori_pred_arr = np.zeros((0, 6))
    model.eval()
    with torch.no_grad():
        for data in test_loader:
            
            data_cali, data_sensor, data_prop = data
            # ========== 新增：数据单位修正 ==========
            data_prop = correct_data_units(data_prop)
            # ======================================

            data_cali = data_cali.to(device)
            data_sensor = data_sensor.to(device)






            cali_flag = torch.tensor([False]).to(device)#测试时也禁用CaliNet
            pos_pred, ori_pred, bt_pred = model((cali_flag, data_sensor))


           # pos_pred, ori_pred, bt_pred = model((data_cali, data_sensor))


            pos_true = data_prop[:, 0:3].numpy()      # unit: mm
            ori_temp = torch.deg2rad(data_prop[:, 3:6])             # quat alpha 3:5, beta 5, gamma 6:
            ori_true = torch.cat((torch.sin(ori_temp[:, 0]).reshape(-1, 1), torch.cos(ori_temp[:, 0]).reshape(-1, 1), 
                                  torch.sin(ori_temp[:, 1]).reshape(-1, 1), torch.cos(ori_temp[:, 1]).reshape(-1, 1), 
                                torch.sin(2*ori_temp[:, 2]).reshape(-1, 1), torch.cos(2*ori_temp[:, 2]).reshape(-1, 1)), axis=1)
            bt_true = data_prop[:, 6].numpy().reshape(-1, 1)

            # 预测值处理
            pos_pred = pos_pred.detach().cpu().numpy()
            ori_pred = ori_pred.detach().cpu().numpy()
            bt_pred = bt_pred.detach().cpu().numpy()
            # ori_pred = F.normalize(ori_pred, p=2, dim=1).detach().cpu().numpy()
            # R_pred = R.from_quat(ori_pred)
            # euler_pred = R_pred.as_euler("XYZ", degrees=True)
            # print("pos_pred: ", pos_pred)
            # print("quat_pred: ", ori_pred)
            # print("euler_pred: ", euler_pred)
            pos_error = np.linalg.norm(pos_true-pos_pred, axis=1)
            rot_error = get_euler6_error(ori_true, ori_pred)
            bt_error = np.linalg.norm(bt_true-bt_pred, axis=1)
            # rot_error = np.linalg.norm(ori_true-ori_pred, axis=1)
            # if rot_error > 0.5:
            #     print("ori_true: ", ori_true)
            #     print("ori_pred: ", ori_pred)
            # print("pos_error: \n", pos_error)
            # print("euler_error: \n", euler_error)
            pos_error_arr = np.append(pos_error_arr, pos_error)
            rot_error_arr = np.append(rot_error_arr, rot_error, axis=0)
            bt_error_arr = np.append(bt_error_arr, bt_error)
            ori_true_arr = np.append(ori_true_arr, ori_true, axis=0)
            ori_pred_arr = np.append(ori_pred_arr, ori_pred, axis=0)

    # 所有样本的均值、方差、最大值、最小值
    print('pos error: mean=%.3f, std=%.3f, min=%.3f, max=%.3f' % 
            (np.mean(pos_error_arr), np.std(pos_error_arr), 
            np.min(pos_error_arr), np.max(pos_error_arr)))
    rot_mean = np.mean(rot_error_arr, axis=0)
    rot_std = np.std(rot_error_arr, axis=0)
    rot_min = np.min(rot_error_arr, axis=0)
    rot_max = np.max(rot_error_arr, axis=0)
    print('alpha error: mean=%.3f, std=%.3f, min=%.3f, max=%.3f' % 
            (rot_mean[0], rot_std[0], rot_min[0], rot_max[0]))
    print('beta error: mean=%.3f, std=%.3f, min=%.3f, max=%.3f' % 
            (rot_mean[1], rot_std[1], rot_min[1], rot_max[1]))
    print('gamma error: mean=%.3f, std=%.3f, min=%.3f, max=%.3f' % 
            (rot_mean[2], rot_std[2], rot_min[2], rot_max[2]))
    print('bt error: mean=%.3f, std=%.3f, min=%.3f, max=%.3f' %
            (np.mean(bt_error_arr), np.std(bt_error_arr),
            np.min(bt_error_arr), np.max(bt_error_arr)))

    # save the model and data
    # if (np.median(pos_error_arr) + rot_median.sum()) < best_test_error:
    #     best_test_error = np.median(pos_error_arr) + rot_median.sum()
    if (np.median(pos_error_arr) + rot_mean[0] + rot_mean[1] + rot_mean[2]) < best_test_error:
        best_test_error = np.median(pos_error_arr) + rot_mean[0] + rot_mean[1] + rot_mean[2]
        save_model("./results/magnet_19mm", "test", epoch, model, optimizer)

        
def args_cfg():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default='1', help='gpu ids: e.g. 0 1 2 3')
    parser.add_argument('--dataset_dir', type=str, default='/mnt/disk1_ssd/sjsu/dataset/annular_magnet2')
    parser.add_argument('--data_cali', type=bool, default=False)
    parser.add_argument('--resize', type=Tuple, default=(8, 8))
    parser.add_argument('--model_path', type=str, default='./results/magnet_19mm/best_test_model.pt')

    return parser.parse_args()

if __name__ == "__main__":

    for epoch in range(num_epochs):
        # print_paras(model)
        train(epoch)
        test(epoch)
        scheduler.step()
        print("lr=%f at %d-th epoch" % (optimizer.param_groups[0]['lr'], epoch))
        # time.sleep(0.2)
    # for data_sensor, data_pose in train_loader:
    #     data_sensor, data_pose = data_sensor.to(device), data_pose.to(device)
    #     print("data_sensor: \n", data_sensor)
    #     print("data_pose: \n", data_pose)
