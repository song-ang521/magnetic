import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class CNNModel6D(torch.nn.Module):
    def __init__(self, fixed_weight=False):
        super(CNNModel6D, self).__init__()
        self.cali = torch.nn.Sequential(
            torch.nn.Conv2d(3, 6, kernel_size=3),   # 3*5*5 -> 6*3*3
            torch.nn.ReLU(),
            torch.nn.Conv2d(6, 12, kernel_size=3),  # 6*3*3 -> 12*1*1
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(12, 6, kernel_size=3, stride=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(6, 3, kernel_size=3, stride=1)
        )
        self.conv1 = torch.nn.Conv2d(3, 100, kernel_size=1)
        self.conv2 = torch.nn.Conv2d(100, 100, kernel_size=3)
        self.conv3 = torch.nn.Conv2d(100, 100, kernel_size=3)
        self.activate = torch.nn.ReLU()
        self.fc1 = torch.nn.Linear(100, 70)
        self.fc2 = torch.nn.Linear(70, 40)
        if fixed_weight:
            # The parameters befor 'for' will be freezed, i.e., requires_grad is set to False
            for param in self.parameters():
                param.requires_grad = False
        self.fc_pos = torch.nn.Linear(40, 3)
        self.fc_ori1 = torch.nn.Linear(40, 2)
        self.fc_ori2 = torch.nn.Linear(40, 2)
        self.fc_ori3 = torch.nn.Linear(40, 2)

        init_modules = [self.conv1, self.conv2, self.conv3, self.fc1, self.fc_pos, 
                        self.fc_ori1, self.fc_ori2, self.fc_ori3]
        for module in init_modules:
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        (data_cali, x) = x
        batch_size = x.size(0)
        if data_cali[0]:
            x = self.cali(x)
        # input x: (n, 3, 5, 5)
        x = self.activate(self.conv1(x))                   # -> (n, 10, 5, 5)
        x = self.activate(self.conv2(x))                   # -> (n, 20, 3, 3)
        x = self.activate(self.conv3(x))                   # -> (n, 30, 1, 1)
        x = x.view(batch_size, -1)                  # flatten        # -> (n, 30)
        x = self.activate(self.fc1(x))                     # -> (n, 10)
        x = self.activate(self.fc2(x))
        pos = self.fc_pos(x)
        # ori_vector = self.fc_ori(x)
        # ori_alpha = F.normalize(ori_vector[:, 0:2], p=2, dim=1)
        # ori_beta = torch.clamp(ori_vector[:, 2],  min=-1, max=1).reshape(-1, 1)
        # ori_gamma = F.normalize(ori_vector[:, 3:], p=2, dim=1)
        # ori = torch.cat((ori_alpha, ori_beta, ori_gamma), dim=1)
        ori1 = self.fc_ori1(x)
        ori1 = F.normalize(ori1, p=2, dim=1)
        # ori2 = self.fc_ori2(x).reshape(-1, 1)
        ori2 = self.fc_ori2(x)
        ori2 = F.normalize(ori2, p=2, dim=1)
        ori3 = self.fc_ori3(x)
        ori3 = F.normalize(ori3, p=2, dim=1)
        ori = torch.cat((ori1, ori2, ori3), 1)
        return pos, ori

class LinearModel(torch.nn.Module):
    def __init__(self):
        super(LinearModel, self).__init__()
        self.linear1 = torch.nn.Linear(75, 150, bias=True)
        self.linear2 = torch.nn.Linear(150, 150, bias=True)
        self.linear3 = torch.nn.Linear(150, 80, bias=True)
        self.linear4 = torch.nn.Linear(80, 50, bias=True)
        self.sigmoid = torch.nn.ReLU()
        # self.sigmoid = torch.nn.Tanh()
        self.fc_pos = torch.nn.Linear(50, 3)
        self.fc_ori = torch.nn.Linear(50, 4)

        init_modules = [self.linear1, self.linear2, self.linear3, 
                        self.linear4, self.fc_pos, self.fc_ori]
        for module in init_modules:
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.sigmoid(self.linear1(x))
        x = self.sigmoid(self.linear2(x))
        x = self.sigmoid(self.linear3(x))
        x = self.sigmoid(self.linear4(x))
        pos = self.fc_pos(x)
        ori = self.fc_ori(x)
        return pos, ori


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 64
        self.feat_out = 512

        # data calibration  传感器校正
        self.cali = torch.nn.Sequential(
            torch.nn.Conv2d(3, 6, kernel_size=3),   # 3*5*5 -> 6*3*3
            torch.nn.ReLU(),
            torch.nn.Conv2d(6, 12, kernel_size=3),  # 6*3*3 -> 12*1*1
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(12, 6, kernel_size=3, stride=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(6, 3, kernel_size=3, stride=1)
        )

        # backbone  基于ResNet的骨干网络
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3,
                               stride=1, padding=0, bias=False)     # 采用3*3替换原文7*7的卷积核
        self.bn1 = nn.BatchNorm2d(64)                               # 采用BN替换原文的maxpool
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # head
        self.fc_pos = torch.nn.Linear(self.feat_out, 3, bias=False)
        self.fc_ori1 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_ori2 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_ori3 = torch.nn.Linear(self.feat_out, 2, bias=False)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):                       # 3 *32*32
        (data_cali, x) = x
        batch_size = x.size(0)
        if data_cali[0]:
            x = self.cali(x)

        out = F.relu(self.bn1(self.conv1(x)))   # 64*32*32
        out = self.layer1(out)                  # 64*32*32
        out = self.layer2(out)                  # 128*16*16
        out = self.layer3(out)                  # 256*8*8
        out = self.layer4(out)                  # 512*4*4
        out = F.avg_pool2d(out, 4)              # 512*1*1
        out = out.view(batch_size, -1)

        # Head
        pos = self.fc_pos(out)
        ori1 = self.fc_ori1(out)
        ori1 = F.normalize(ori1, p=2, dim=1)
        ori2 = self.fc_ori2(out)
        ori2 = F.normalize(ori2, p=2, dim=1)
        ori3 = self.fc_ori3(out)
        ori3 = F.normalize(ori3, p=2, dim=1)
        ori = torch.cat((ori1, ori2, ori3), 1)
        return pos, ori

class BasicBlock2(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock2, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet2(nn.Module):
    def __init__(self, block, num_blocks, freeze_bn=False):
        super(ResNet2, self).__init__()
        self.in_planes = 64
        self.feat_out = 256
        self.freeze_bn = freeze_bn

        # data calibration
        self.dae = torch.nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(32, 3, kernel_size=1, bias=False),
        )
        self.ae_loss = 0

        # backbone
        self.conv1 = nn.Conv2d(3, 64, kernel_size=1,
                               stride=1, padding=0, bias=False)     
        self.bn1 = nn.BatchNorm2d(64)                              
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)

        # head
        self.fc_pos = torch.nn.Linear(self.feat_out, 3, bias=False)
        self.fc_ori1 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_ori2 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_ori3 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_bt = torch.nn.Linear(self.feat_out, 1, bias=False)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):                       # 3 *32*32
        (data_cali, x) = x
        batch_size = x.size(0)
        if data_cali[0]:
            # x_noise = x + torch.rand_like(x) * 5
            x_hat = self.dae(x)
            self.ae_loss = F.mse_loss(x, x_hat)
        else:
            x_hat = x

        # backbone
        out = F.relu(self.bn1(self.conv1(x_hat)))   # 64*8*8
        out = self.layer1(out)                  # 64*8*8
        out = self.layer2(out)                  # 128*4*4
        out = self.layer3(out)                  # 256*2*2
        out = F.avg_pool2d(out, 2)              # 256*1*1
        out = out.view(batch_size, -1)

        # Head
        pos = self.fc_pos(out)
        ori1 = self.fc_ori1(out)
        ori1 = F.normalize(ori1, p=2, dim=1)
        ori2 = self.fc_ori2(out)
        ori2 = F.normalize(ori2, p=2, dim=1)
        ori3 = self.fc_ori3(out)
        ori3 = F.normalize(ori3, p=2, dim=1)
        ori = torch.cat((ori1, ori2, ori3), 1)
        bt = self.fc_bt(out)
        return pos, ori, bt

    def train(self, mode = True):
        super().train(mode)
        if self.freeze_bn:
            self.bn1.eval()
            for m in self.layer1.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            for m in self.layer2.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            for m in self.layer3.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

class BasicBlock3(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock3, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet3(nn.Module):
    def __init__(self, block, num_blocks, freeze_bn=False):
        super(ResNet3, self).__init__()
        self.in_planes = 64
        self.feat_out = 256
        self.freeze_bn = freeze_bn

        # data calibration
        self.dae = torch.nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1, bias=False),
        )
        self.ae_out = 0

        # backbone
        self.conv1 = nn.Conv2d(3, 64, kernel_size=1,
                               stride=1, padding=0, bias=False)     
        self.bn1 = nn.BatchNorm2d(64)                               
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)      # 32*5*5
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)      # 64*3*3
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)     # 128*2*2

        # head
        self.fc_pos = torch.nn.Linear(self.feat_out, 3, bias=False)
        self.fc_ori1 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_ori2 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_ori3 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_bt = torch.nn.Linear(self.feat_out, 1, bias=False)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):                       # 3 *32*32
        (data_cali, x) = x
        batch_size = x.size(0)
        if data_cali[0]:
            x_hat = self.dae(x)
            self.ae_out = x_hat
        else:
            x_hat = x

        # backbone
        out = F.relu(self.bn1(self.conv1(x_hat)))   # 64*8*8
        out = self.layer1(out)                  # 64*8*8
        out = self.layer2(out)                  # 128*4*4
        out = self.layer3(out)                  # 256*2*2
        out = F.avg_pool2d(out, 2)              # 256*1*1
        out = out.view(batch_size, -1)

        # Head
        pos = self.fc_pos(out)
        ori1 = self.fc_ori1(out)
        ori1 = F.normalize(ori1, p=2, dim=1)
        ori2 = self.fc_ori2(out)
        ori2 = F.normalize(ori2, p=2, dim=1)
        ori3 = self.fc_ori3(out)
        ori3 = F.normalize(ori3, p=2, dim=1)
        ori = torch.cat((ori1, ori2, ori3), 1)
        bt = self.fc_bt(out)
        return pos, ori, bt

    def train(self, mode = True):
        super().train(mode)
        if self.freeze_bn:
            self.bn1.eval()
            for m in self.layer1.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            for m in self.layer2.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            for m in self.layer3.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

def ResNet18():
    return ResNet(BasicBlock, [2, 2, 2, 2])

def ResNet12(freeze_bn=False):
    return ResNet2(BasicBlock2, [2, 2, 2], freeze_bn)

def ResNet10(freeze_bn=False):
    return ResNet3(BasicBlock3, [2, 2, 2], freeze_bn)


if __name__ == "__main__":#主函数标准写法
    model = ResNet10()
    print(model)

    input = torch.ones((1, 3, 5, 5))
    cali = torch.tensor([True])
    model2 = CNNModel6D()
    model2((cali, input))