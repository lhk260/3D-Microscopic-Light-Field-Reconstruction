import imageio.v3 as iio
import matplotlib.pyplot as plt

# 加载 .tif 文件
lf_169 = iio.imread("LF_data/LF_169views.tif")  # 替换为实际路径

# 显示第 84 张图像
plt.imshow(lf_169[84], cmap='gray')
plt.title("View 84")
plt.show()

# 假设 psf_169 是另一个数据集
psf_169 = iio.imread("PSF_169/psf_084.tif")  # 替换为实际路径

# 显示 PSF 的第 84 张图像，z=30
plt.imshow(psf_169[30], cmap='hot')
plt.title("PSF view 84, z=30")
plt.show()