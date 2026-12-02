import numpy as np  # 数值计算


# 定义一个类，用于封装船舶物理特性
class PhysicsModel:
    # 初始化
    def __init__(self, mass, inertia, linear_damping, quadratic_damping=None):
        """
        船舶物理模型初始化 - 包含科里奥利和向心矩阵，以及二阶水动力阻尼
        :param mass: 质量矩阵 [m11, m22, m33]
        :param inertia: 转动惯量
        :param linear_damping: 线性阻尼系数 [d11, d22, d33]
        :param quadratic_damping: 二阶水动力阻尼系数 [X_uu, Y_vv, N_rr]
        """
        # 质量矩阵 (3x3)
        self.M = np.diag([mass[0], mass[1], inertia])

        # 阻尼矩阵 (3x3) - 线性部分
        self.D_linear = np.diag(linear_damping)

        # 二阶水动力阻尼系数
        if quadratic_damping is None:
            # 默认二阶阻尼系数（基于USVDynamicsModel的参数）
            self.quadratic_damping = np.array([11.00, 33.63, 5.68])  # [X_uu, Y_vv, N_rr]
        else:
            self.quadratic_damping = np.array(quadratic_damping)

        # 推进器配置参数
        self.thruster_distance = 0.19  # 推进器间距(m)
        self.thruster_angle = np.deg2rad(0)  # 推进器安装角度

    def compute_quadratic_damping_matrix(self, nu):
        """
        计算二阶非线性阻尼矩阵
        :param nu: 速度向量 [u, v, r]
        :return: 二阶非线性阻尼矩阵 (3x3)
        """
        u, v, r = nu

        # 二阶阻尼矩阵 - 对角矩阵，与速度绝对值成正比
        D_quadratic = np.diag([
            self.quadratic_damping[0] * abs(u),  # X_uu * |u|
            self.quadratic_damping[1] * abs(v),  # Y_vv * |v|
            self.quadratic_damping[2] * abs(r)  # N_rr * |r|
        ])

        return D_quadratic

    def compute_total_damping_matrix(self, nu):
        """
        计算总阻尼矩阵，包含线性阻尼和二阶非线性阻尼
        :param nu: 速度向量 [u, v, r]
        :return: 总阻尼矩阵 (3x3)
        """
        D_linear = self.D_linear
        D_quadratic = self.compute_quadratic_damping_matrix(nu)

        return D_linear + D_quadratic

    # 定义推动力和力矩的函数
    def propulsion_forces(self, T_left, T_right):
        """
        计算推进器产生的力和力矩
        :param T_left: 左推进器推力(N)
        :param T_right: 右推进器推力(N)
        :return: 力/力矩向量 [X, Y, N]
        """
        # 纵向力分量
        Fx = (T_left + T_right) * np.cos(self.thruster_angle)
        # 横向力分量
        Fy = 0
        # 转艏力矩
        N = (T_right - T_left) * self.thruster_distance * np.cos(self.thruster_angle)

        return np.array([Fx, Fy, N])

    # 定义科里奥利和向心矩阵函数
    def coriolis_matrix(self, nu):
        """
        计算科里奥利和向心矩阵 C(ν)
        :param nu: 速度向量 [u, v, r]
        :return: 科里奥利矩阵 (3x3)
        """
        # nu需要外部代码给出数据
        u, v, r = nu
        m11, m22, m33 = np.diag(self.M)

        # 根据标准船舶动力学公式计算科里奥利矩阵
        # 对于3自由度模型，科里奥利矩阵为反对称矩阵
        C = np.array([
            [0, 0, -m22 * v],
            [0, 0, m11 * u],
            [m22 * v, -m11 * u, 0]
        ], dtype=float)  # 数据保证是浮点型

        return C

    # 定义更新位置函数 - 修改为包含二阶阻尼
    def update(self, eta, nu, tau, dt):
        """
        更新船舶状态 - 使用位置和速度，包含二阶水动力阻尼
        :param eta: 位置/姿态向量 [x, y, psi]本地坐标系下的绝对位置信息
        :param nu: 速度向量 [u, v, r]机体坐标系下的相对速度信息
        :param tau: 外力/力矩向量 [X, Y, N]
        :param dt: 时间步长(s)
        :return: 更新后的位置和速度 (eta_new, nu_new)
        """
        # 计算加速度：ν_dot = M⁻¹ [τ - C(ν)ν - D(ν)ν]
        C = self.coriolis_matrix(nu)

        # 使用包含二阶阻尼的总阻尼矩阵
        D = self.compute_total_damping_matrix(nu)

        coriolis_force = C @ nu  # @是两个矩阵直接相乘
        damping_force = D @ nu
        nu_dot = np.linalg.inv(self.M) @ (tau - coriolis_force - damping_force)

        # 更新速度
        nu_new = nu + nu_dot * dt

        # 更新位置
        psi = eta[2]  # 角度信息
        R = np.array([
            [np.cos(psi), -np.sin(psi), 0],
            [np.sin(psi), np.cos(psi), 0],
            [0, 0, 1]
        ])
        eta_dot = R @ nu_new
        eta_new = eta + eta_dot * dt

        # 规范化角度（仿真的时候使用还是没有标准化的角度，还是需要规范化）
        eta_new[2] = (eta_new[2] + np.pi) % (2 * np.pi) - np.pi

        return eta_new, nu_new

    def compute_acceleration(self, nu, T_left, T_right):
        """
        根据模型计算加速度 ν_dot，包含二阶水动力阻尼效应
        :param nu: 速度向量 [u, v, r]
        :param T_left: 左推进器推力(N)
        :param T_right: 右推进器推力(N)
        :return: 加速度向量 [u_dot, v_dot, r_dot]
        """
        # 计算控制输入
        tau = self.propulsion_forces(T_left, T_right)

        # 计算科里奥利矩阵
        C = self.coriolis_matrix(nu)

        # 计算包含二阶阻尼的总阻尼矩阵
        D = self.compute_total_damping_matrix(nu)

        # 计算模型预测的加速度
        nu_dot = np.linalg.inv(self.M) @ (tau - C @ nu - D @ nu)
        return nu_dot

    def simulate_trajectory(self, initial_eta, initial_nu, T_left_seq, T_right_seq, dt=0.1):
        """
        基于改进的物理模型模拟轨迹，包含二阶水动力阻尼效应
        :param initial_eta: 初始位置/姿态 [x, y, psi]
        :param initial_nu: 初始速度 [u, v, r]
        :param T_left_seq: 左推力序列
        :param T_right_seq: 右推力序列
        :param dt: 时间步长
        :return: 位置轨迹和速度轨迹
        """
        n_steps = len(T_left_seq)
        eta_trajectory = np.zeros((n_steps, 3))
        nu_trajectory = np.zeros((n_steps, 3))

        # 设置初始条件
        eta_trajectory[0] = initial_eta
        nu_trajectory[0] = initial_nu

        # 数值积分计算轨迹
        for i in range(n_steps - 1):
            eta = eta_trajectory[i]
            nu = nu_trajectory[i]
            T_left = T_left_seq[i]
            T_right = T_right_seq[i]

            # 计算控制输入
            tau = self.propulsion_forces(T_left, T_right)

            # 更新状态
            eta_new, nu_new = self.update(eta, nu, tau, dt)

            eta_trajectory[i + 1] = eta_new
            nu_trajectory[i + 1] = nu_new

        return eta_trajectory, nu_trajectory

