from math import *
import numpy as np

class AnnularMagnetModel():
    def __init__(self, a, r_outer, r_inner, M) -> None:
        self.a = a                  # half length of the annular magnet (m)
        self.r_outer = r_outer      # outer radius (m)
        self.r_inner = r_inner      # inner radius (m)
        self.M = M                  # 充磁强度
        self.Vm = 2*a * pi * (r_outer**2 - r_inner**2)   # volume of the annular magnet
        
        self.mu_0 = 4*pi*10**-7      # 
        self.mu_r = 1.0997785406     # relative permeability
        self.K = self.mu_0 * self.mu_r * M / (4*pi)
        self.n = 200                 # 辛普森积分公式的参数，圆柱形磁铁直径分成的份数

    def set_M(self, M=890000):
        self.M = M
        self.K = self.mu_0 * self.mu_r * M / (4*pi)

    def get_Bt(self):
        return self.K * self.Vm

    def fx(self, z0, r, x, y, z):
        '''
        z0: 
        r:  圆柱形永磁体的半径
        '''
        a = self.a
        r2_z02 = sqrt(r**2 - z0**2)
        x_a = (x - a)**2
        z_z0 = (z - z0)**2
        xa = (x + a)**2

        term1_num = y + r2_z02
        term1_den = (x_a + z_z0) * sqrt( x_a + z_z0 + (y+r2_z02)**2 )

        term2_num = y - r2_z02
        term2_den = (x_a + z_z0) * sqrt( x_a + z_z0 + (y-r2_z02)**2 )

        term3_num = y + r2_z02
        term3_den = (xa + z_z0) * sqrt( xa + z_z0 + (y+r2_z02)**2 )

        term4_num = y - r2_z02
        term4_den = (xa + z_z0) * sqrt( xa + z_z0 + (y-r2_z02)**2 )

        return self.K*(z-z0)*(term1_num/term1_den - term2_num/term2_den - term3_num/term3_den + term4_num/term4_den)


    def fy(self, z0, r, x, y, z):
        '''
        
        '''
        a = self.a
        y_r2_z02 = (y - sqrt(r**2 - z0**2))**2
        yr2_z02  = (y + sqrt(r**2 - z0**2))**2
        x_a = (x - a)**2
        xa  = (x + a)**2
        z_z0 = (z - z0)**2

        term1_num = x + a
        term1_den = (y_r2_z02 + z_z0) * sqrt(xa + z_z0 + y_r2_z02)

        term2_num = x - a
        term2_den = (y_r2_z02 + z_z0) * sqrt(x_a + z_z0 + y_r2_z02)

        term3_num = x + a
        term3_den = (yr2_z02 + z_z0) * sqrt(xa + z_z0 + yr2_z02)

        term4_num = x - a
        term4_den = (yr2_z02 + z_z0) * sqrt(x_a + z_z0 + yr2_z02)

        return self.K*(z-z0)*(term1_num/term1_den - term2_num/term2_den - term3_num/term3_den + term4_num/term4_den)


    def fz(self, z0, r, x, y, z):
        '''
        
        '''
        a = self.a
        y_r2_z02 = y - sqrt(r**2 - z0**2)
        yr2_z02  = y + sqrt(r**2 - z0**2)
        y_r2_z02_2 = y_r2_z02**2
        yr2_z02_2 = yr2_z02**2
        x_a = (x - a)**2
        xa  = (x + a)**2
        z_z0 = (z - z0)**2

        term1_num = (yr2_z02)*(x + a)
        term1_den = (yr2_z02_2 + z_z0)*sqrt(xa + yr2_z02_2 + z_z0)

        term2_num = (yr2_z02)*(x - a)
        term2_den = (yr2_z02_2 + z_z0)*sqrt(x_a + yr2_z02_2 + z_z0)

        term3_num = (y_r2_z02)*(x + a)
        term3_den = (y_r2_z02_2 + z_z0)*sqrt(xa + y_r2_z02_2 + z_z0)

        term4_num = (y_r2_z02)*(x - a)
        term4_den = (y_r2_z02_2 + z_z0)*sqrt(x_a + y_r2_z02_2 + z_z0)

        term5_num = (x - a)*(yr2_z02)
        term5_den = (x_a + z_z0)*sqrt(x_a + yr2_z02_2 + z_z0)

        term6_num = (x - a)*(y_r2_z02)
        term6_den = (x_a + z_z0)*sqrt(x_a + y_r2_z02_2 + z_z0)

        term7_num = (x + a)*(yr2_z02)
        term7_den = (xa + z_z0)*sqrt(xa + yr2_z02_2 + z_z0)

        term8_num = (x + a)*(y_r2_z02)
        term8_den = (xa + z_z0)*sqrt(xa + y_r2_z02_2 + z_z0)

        return self.K*((term1_num/term1_den - term2_num/term2_den)
                -(term3_num/term3_den - term4_num/term4_den)
                -(term5_num/term5_den - term6_num/term6_den)
                +(term7_num/term7_den - term8_num/term8_den)
                )

    def Bx(self, r, x, y, z):
        '''
        r:          圆柱形磁铁的半径
        x, y, z:    在圆柱形磁铁坐标系下, 空间某一点(x,y,z)的磁通量密度
        '''
        h = 2*r/self.n
        z0_k0 = np.arange(-r, r, h)
        z0_k1 = z0_k0 + h/2
        r_arr = np.repeat(r, z0_k0.size)
        x_arr = np.repeat(x, z0_k0.size)
        y_arr = np.repeat(y, z0_k0.size)
        z_arr = np.repeat(z, z0_k0.size)

        term1 = self.fx(z0=-r, r=r, x=x, y=y, z=z)
        term2 = self.fx(z0=r, r=r, x=x, y=y, z=z)
        term3 = 2*np.sum( list(map(self.fx, z0_k0, r_arr, x_arr, y_arr, z_arr)) )
        term4 = 4*np.sum( list(map(self.fx, z0_k1, r_arr, x_arr, y_arr, z_arr)) )

        return (h/6)*(term1 + term2 + term3 + term4)


    def By(self, r, x, y, z):
        '''
        r:          圆柱形磁铁的半径
        x, y, z:    在圆柱形磁铁坐标系下, 空间某一点(x,y,z)的磁通量密度
        '''
        h = 2*r/self.n
        z0_k0 = np.arange(-r, r, h)
        z0_k1 = z0_k0 + h/2
        r_arr = np.repeat(r, z0_k0.size)
        x_arr = np.repeat(x, z0_k0.size)
        y_arr = np.repeat(y, z0_k0.size)
        z_arr = np.repeat(z, z0_k0.size)

        term1 = self.fy(z0=-r, r=r, x=x, y=y, z=z)
        term2 = self.fy(z0=r, r=r, x=x, y=y, z=z)
        term3 = 2*np.sum( list(map(self.fy, z0_k0, r_arr, x_arr, y_arr, z_arr)) )
        term4 = 4*np.sum( list(map(self.fy, z0_k1, r_arr, x_arr, y_arr, z_arr)) )

        return (h/6)*(term1 + term2 + term3 + term4)


    def Bz(self, r, x, y, z):
        '''
        r:          圆柱形磁铁的半径
        x, y, z:    在圆柱形磁铁坐标系下, 空间某一点(x,y,z)的磁通量密度
        '''
        h = 2*r/self.n
        z0_k0 = np.arange(-r, r, h)
        z0_k1 = z0_k0 + h/2
        r_arr = np.repeat(r, z0_k0.size)
        x_arr = np.repeat(x, z0_k0.size)
        y_arr = np.repeat(y, z0_k0.size)
        z_arr = np.repeat(z, z0_k0.size)

        term1 = self.fz(z0=-r, r=r, x=x, y=y, z=z)
        term2 = self.fz(z0=r, r=r, x=x, y=y, z=z)
        term3 = 2*np.sum( list(map(self.fz, z0_k0, r_arr, x_arr, y_arr, z_arr)) )
        term4 = 4*np.sum( list(map(self.fz, z0_k1, r_arr, x_arr, y_arr, z_arr)) )

        return (h/6)*(term1 + term2 + term3 + term4)


    def Bcylinder(self, r, x, y, z):
        B_x = self.Bx(r, x, y, z)
        B_y = self.By(r, x, y, z)
        B_z = self.Bz(r, x, y, z)

        return np.array([B_x, B_y, B_z])


    def Bannular(self, x, y, z):
        B_outer = self.Bcylinder(self.r_outer, x, y, z)
        B_inner = self.Bcylinder(self.r_inner, x, y, z)

        return B_outer - B_inner


if __name__ == "__main__":
    # N35 NdFeB annular Magnet    磁环  19-13.3 * 25
    a = 12.5* 10**-3                  # half length of the annular magnet (m)
    r_outer = 9.5 * 10**-3          # outer radius (m)
    r_inner = 6.65 * 10**-3          # inner radius (m)
    M = 890000                       # 充磁强度

    annular_model = AnnularMagnetModel(a=a, r_outer=r_outer, r_inner=r_inner, M=M)

    # calculate Bt
    mu_0 = 4*pi*10**-7      # 
    mu_r = 1.0997785406     # relative permeability
    K = mu_0 * mu_r * M / (4*pi)
    Vm = 2*a * pi * (r_outer**2 - r_inner**2)
    Bt = K*Vm
    print("Bt: ", Bt)

    # 空间某一点P(x, y, z)
    x_arr = np.repeat(0, 9) * 10**-3
    # y_arr = np.arange(-12, 13, 3) * 10**-3
    y_arr = np.repeat(0, 9) * 10**-3
    z_arr = np.repeat(-100, 9) * 10**-3
    
    for index in range(0, 1, 1):
        print("x_arr: ", x_arr[index])
        print("y_arr: ", y_arr[index])
        print("z_arr: ", z_arr[index])

        B_annular = annular_model.Bannular(x_arr[index], y_arr[index], z_arr[index])
        print('B_annular: ', B_annular)
