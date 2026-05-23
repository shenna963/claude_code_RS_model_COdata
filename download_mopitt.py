#!/usr/bin/env python3
"""
下载 MOPITT (Terra) 卫星 CO 数据
时间范围: 2022年10月 + 9月/11月替代数据
空间范围: 亚洲地区 (60°E–150°E, 0°–60°N)

由于2022年10月3-29日 MOPITT 数据缺失，采用以下替代方案：
  - MOP03JM.009: 2022年10月月均格点产品 (TIR+NIR联合反演, 9层廓线+柱浓度)
  - MOP02T.009 + MOP03J.009: 2022年9月10-15日每日数据 (L2廓线+L3格点)
  - MOP02T.009 + MOP03J.009: 2022年11月10-15日每日数据 (L2廓线+L3格点)
  - MOP02T.009 + MOP03J.009: 2022年10月残余数据 (1, 2, 30日)

产品说明:
  MOP02T.009: Level 2 轨道数据 (TIR), 含10层CO垂直廓线、柱总量、平均核矩阵
  MOP03J.009: Level 3 日平均格点 (TIR+NIR), 含9层CO垂直廓线、柱总量
  MOP03JM.009: Level 3 月均格点 (TIR+NIR), 含9层CO垂直廓线、柱总量
"""

import earthaccess
import os
from datetime import datetime

# ====== 配置 ======
BASE_DIR = r"c:\Users\shenn\Desktop\AI大模型\mopitt_data"

# 产品 concept_id 对照表
PRODUCTS = {
    "MOP02T_V9": "C3442475206-LARC_CLOUD",      # L2 TIR 垂直廓线
    "MOP03J_V9": "C3442474619-LARC_CLOUD",      # L3 日平均格点 TIR+NIR
    "MOP03JM_V9": "C3442474658-LARC_CLOUD",     # L3 月均格点 TIR+NIR
}

# 下载任务: (标签, 产品key, 时间范围, 输出子目录)
DOWNLOAD_TASKS = [
    # --- 10月月均 ---
    ("10月月均", "MOP03JM_V9", ("2022-10-01", "2022-10-31"), "monthly_202210"),

    # --- 9月10-15日 ---
    ("9月10-15日 L2廓线", "MOP02T_V9", ("2022-09-10", "2022-09-15"), "daily_20220910_15"),
    ("9月10-15日 L3格点", "MOP03J_V9", ("2022-09-10", "2022-09-15"), "daily_20220910_15"),

    # --- 11月10-15日 ---
    ("11月10-15日 L2廓线", "MOP02T_V9", ("2022-11-10", "2022-11-15"), "daily_20221110_15"),
    ("11月10-15日 L3格点", "MOP03J_V9", ("2022-11-10", "2022-11-15"), "daily_20221110_15"),

    # --- 10月残余 (1, 2, 30日) ---
    ("10月残余 L2廓线", "MOP02T_V9", ("2022-10-01", "2022-10-02"), "daily_202210_remaining"),
    ("10月残余 L3格点", "MOP03J_V9", ("2022-10-01", "2022-10-02"), "daily_202210_remaining"),
    ("10月30日 L2廓线", "MOP02T_V9", ("2022-10-30", "2022-10-30"), "daily_202210_remaining"),
    ("10月30日 L3格点", "MOP03J_V9", ("2022-10-30", "2022-10-30"), "daily_202210_remaining"),
]


def download_task(label, product_key, temporal, subdir):
    """下载单个任务"""
    concept_id = PRODUCTS[product_key]
    local_path = os.path.join(BASE_DIR, subdir)
    os.makedirs(local_path, exist_ok=True)

    results = earthaccess.search_data(
        concept_id=concept_id,
        temporal=temporal,
        count=-1,
    )

    if len(results) == 0:
        print(f"  [跳过] 未找到数据")
        return []

    print(f"  找到 {len(results)} 个文件，下载到 {subdir}/ ...")
    downloaded = earthaccess.download(results, local_path=local_path, threads=4)
    total_mb = sum(os.path.getsize(f) for f in downloaded) / (1024 * 1024)
    print(f"  完成! {len(downloaded)} 个文件, 共 {total_mb:.1f} MB")
    return downloaded


def main():
    print("=" * 60)
    print("MOPITT CO 数据批量下载")
    print("=" * 60)
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"输出目录: {BASE_DIR}")
    print()

    # 1. 登录
    print("登录 NASA Earthdata...")
    auth = earthaccess.login(strategy="environment")
    print("登录成功!\n")

    # 2. 执行所有下载任务
    total_files = 0
    for label, product_key, temporal, subdir in DOWNLOAD_TASKS:
        print(f"[{label}] {product_key}  {temporal[0]} ~ {temporal[1]}")
        files = download_task(label, product_key, temporal, subdir)
        total_files += len(files)
        print()

    # 3. 汇总
    print("=" * 60)
    print(f"全部下载完成! 共 {total_files} 个文件")
    print(f"数据目录: {BASE_DIR}")
    print()
    print("目录结构:")
    for root, dirs, files in os.walk(BASE_DIR):
        level = root.replace(BASE_DIR, "").count(os.sep)
        indent = "  " * level
        folder = os.path.basename(root)
        if folder != os.path.basename(BASE_DIR):
            print(f"{indent}[{folder}]")
        subindent = "  " * (level + 1)
        for f in sorted(files):
            size_mb = os.path.getsize(os.path.join(root, f)) / (1024 * 1024)
            print(f"{subindent}{f}  ({size_mb:.1f} MB)")
    print()
    print("下一步: 运行 analyze_mopitt.py 进行数据分析和可视化")


if __name__ == "__main__":
    main()
