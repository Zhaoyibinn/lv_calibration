import numpy as np

# 定义角度
theta_y = np.radians(90-22.5)
theta_z = np.radians(-90)
theta_x = np.radians(-90)

# 绕X轴旋转矩阵
R_x = np.array([
    [1, 0, 0],
    [0, np.cos(theta_x), -np.sin(theta_x)],
    [0, np.sin(theta_x), np.cos(theta_x)]
])

# 绕Y轴旋转矩阵
R_y = np.array([
    [np.cos(theta_y), 0, np.sin(theta_y)],
    [0, 1, 0],
    [-np.sin(theta_y), 0, np.cos(theta_y)]
])

# 绕Z轴旋转矩阵
R_z = np.array([
    [np.cos(theta_z), -np.sin(theta_z), 0],
    [np.sin(theta_z), np.cos(theta_z), 0],
    [0, 0, 1]
])


# R = R_y @ R_z @ R_x
R = R_y @ R_z
print(R)
