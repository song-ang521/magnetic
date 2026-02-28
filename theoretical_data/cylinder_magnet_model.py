

from math import *
import numpy as np
import random

class CylinderMagnetModel():#定义圆柱形磁铁的参数
    def __init__(self, sensor_pos, a=10*1e-3, r=5*1e-3, M=890000) -> None:
        self.a = a                  # length of the cylinder magnet (m)
        self.r = r                  # radius (m)
        self.M = M                  # Magnetization，这个M是什么意思
        self.Vm = pi * r**2 * a     # volume of the cylinder magnet圆柱形磁铁的体积

        self.mu_0 = 4*pi*10**-7     # 
        self.mu_r = 1.0997785406    # relative permeability相对磁导率，这个数值是怎么得到的：测量得到，可由实验手册查询。
        self.Bt = self.mu_0 * self.mu_r * M * self.Vm / (4*pi)
        # self.Bt = 8.105*1e-8        # N35 magnet
        # self.Bt = 5.535*1e-8        # annular magnet     
        self.sensor_pos = sensor_pos
        random.seed(1024)#设置随机数种子保证结果可复现

    def Bcylinder(self, magnet_pos, magnet_ori):#定义计算方法
        a = magnet_pos[0]
        b = magnet_pos[1]
        c = magnet_pos[2]
        m = magnet_ori[0]
        n = magnet_ori[1]
        p = magnet_ori[2]

        Bm = np.zeros(self.sensor_pos.shape)

        for i in range(self.sensor_pos.shape[0]):
            x = self.sensor_pos[i][0]
            y = self.sensor_pos[i][1]
            z = self.sensor_pos[i][2]
            
            R = sqrt( (x-a)*(x-a) + (y-b)*(y-b) + (z-c)*(z-c) )
            R3 = R**3
            R5 = R**5

            Bx1 = 3*(m*(x-a)+n*(y-b)+p*(z-c))*(x-a)/R5
            Bx2 = m/R3
            Bx_calc = self.Bt*(Bx1-Bx2)

            By1 = 3*(m*(x-a)+n*(y-b)+p*(z-c))*(y-b)/R5
            By2 = n/R3
            By_calc = self.Bt*(By1-By2)

            Bz1 = 3*(m*(x-a)+n*(y-b)+p*(z-c))*(z-c)/R5
            Bz2 = p/R3
            Bz_calc = self.Bt*(Bz1-Bz2)     
            
            Bm[i][0] = Bx_calc
            Bm[i][1] = By_calc
            Bm[i][2] = Bz_calc#将计算出的磁场分量存储到结果数组中

            # add noise
            # mu = 0
            # sigma = 0.12
            # Bm[i][0] = Bx_calc + random.gauss(mu, sigma)*1e-6
            # Bm[i][1] = By_calc + random.gauss(mu, sigma)*1e-6
            # Bm[i][2] = Bz_calc + random.gauss(mu, sigma)*1e-6
        return Bm

if __name__ == "__main__":

    print("Cylinder Magnetic Field Based on Dipole Model")
    a = 5 * 10**-3           # half length of the annular magnet (m)
    r = 10 * 10**-3          # outer radius (m)
    M = 890000               # magnetization

    sensor_positions = np.array([[0.08, 0.08, 0.0005], [0.04, 0.08, 0.0005]])#创建了一个变量用来储存两个传感器在三维坐标系的位置

    cylinder_model = CylinderMagnetModel(sensor_pos=sensor_positions)#
#这行代码是创建一个名为 cylinder_model的 CylinderMagnetModel类的实例（对象），
# 并将之前定义好的传感器位置数组 sensor_positions传递给它的初始化方法 __init__中的 sensor_pos参数
    magnet_pos = [-0.04, -0.04, 0.05]
    magnet_ori = [-1, 0, 0]
    Bm = cylinder_model.Bcylinder(magnet_pos, magnet_ori)
    print(Bm)