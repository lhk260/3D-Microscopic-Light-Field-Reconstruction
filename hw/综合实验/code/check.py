import numpy as np

data = np.load('BrainHighSNR_20X_S1_C2_1.npy')
print(data.shape)  # 输出维度信息
print(data.ndim)   # 输出维度的数量（几维）