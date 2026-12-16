import rasterio
import numpy as np

def replace_invalid_values(tiff_path, output_path):
    with rasterio.open(tiff_path) as ds:
        # 读取数据，并将其转换为浮动类型
        data = ds.read(1).astype(np.float32)  # 将数据转换为float类型

        # 替换无效值为 NaN 或者其他值（如 0）
        data[data == -32768] = np.nan  # 将无效值替换为 NaN

        # 保存新的数据
        profile = ds.profile  # 获取原始数据的配置信息
        with rasterio.open(output_path, 'w', **profile) as dest:
            dest.write(data, 1)  # 写入修改后的数据

        print(f"[INFO] 无效值已替换，新的 TIFF 文件保存至 {output_path}")

if __name__ == "__main__":
    # 输入文件路径和输出文件路径
    tiff_file_path = "D:\\project1\\DEM\\output_dem_resampled.tif"
    output_file_path = "D:\\project1\\DEM\\output_dem_fixed.tif"
    replace_invalid_values(tiff_file_path, output_file_path)
