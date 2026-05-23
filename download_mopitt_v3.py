#!/usr/bin/env python3
"""逐个下载 MOPITT 剩余数据文件"""

import earthaccess
import os
import glob

BASE_DIR = r"c:\Users\shenn\Desktop\AI大模型\mopitt_data"

# 剩余任务
TASKS = [
    # 11月 L3 格点 (小文件 ~25MB)
    ("C3442474619-LARC_CLOUD", ("2022-11-10", "2022-11-15"), "daily_20221110_15"),
    # 11月 L2 廓线
    ("C3442475206-LARC_CLOUD", ("2022-11-10", "2022-11-15"), "daily_20221110_15"),
    # 10月残余 L3 格点
    ("C3442474619-LARC_CLOUD", ("2022-10-01", "2022-10-02"), "daily_202210_remaining"),
    # 10月30日 L3
    ("C3442474619-LARC_CLOUD", ("2022-10-30", "2022-10-30"), "daily_202210_remaining"),
    # 10月残余 L2 廓线
    ("C3442475206-LARC_CLOUD", ("2022-10-01", "2022-10-02"), "daily_202210_remaining"),
    # 10月30日 L2
    ("C3442475206-LARC_CLOUD", ("2022-10-30", "2022-10-30"), "daily_202210_remaining"),
]


def main():
    print("登录 NASA Earthdata...")
    auth = earthaccess.login(strategy="environment")
    print("登录成功!\n")

    for concept_id, temporal, subdir in TASKS:
        local_dir = os.path.join(BASE_DIR, subdir)
        os.makedirs(local_dir, exist_ok=True)

        print(f"[{subdir}] 搜索 {temporal} ...")
        results = earthaccess.search_data(
            concept_id=concept_id, temporal=temporal, count=-1
        )

        if len(results) == 0:
            print(f"  无数据\n")
            continue

        # 过滤掉已存在的文件
        to_download = []
        for g in results:
            fname = g["umm"]["GranuleUR"]
            dest = os.path.join(local_dir, fname)
            if os.path.exists(dest) and os.path.getsize(dest) > 10 * 1024 * 1024:
                print(f"  跳过(已存在): {fname}")
            else:
                if os.path.exists(dest):
                    os.remove(dest)
                to_download.append(g)

        if len(to_download) == 0:
            print(f"  全部已存在\n")
            continue

        print(f"  下载 {len(to_download)} 个文件 (单线程)...")
        for granule in to_download:
            fname = granule["umm"]["GranuleUR"]
            print(f"    {fname} ...", end=" ", flush=True)
            try:
                # 每次下载单个文件
                earthaccess.download([granule], local_path=local_dir, threads=1)
                dest = os.path.join(local_dir, fname)
                if os.path.exists(dest):
                    size_mb = os.path.getsize(dest) / (1024 * 1024)
                    print(f"完成 ({size_mb:.0f} MB)")
                else:
                    print(f"未生成文件, 重试中...")
                    # 重试一次
                    earthaccess.download([granule], local_path=local_dir, threads=1)
                    if os.path.exists(dest):
                        print(f"重试成功 ({os.path.getsize(dest)/(1024*1024):.0f} MB)")
                    else:
                        print(f"仍然失败")
            except Exception as e:
                print(f"出错: {e}")

        print()

    print("=" * 50)
    print("全部下载完成!")
    print("=" * 50)
    # 列出所有文件
    for root, dirs, files in os.walk(BASE_DIR):
        for f in sorted(files):
            if f.endswith(".he5"):
                full = os.path.join(root, f)
                size_mb = os.path.getsize(full) / (1024 * 1024)
                rel = os.path.relpath(root, BASE_DIR)
                dir_label = rel if rel != "." else "root"
                print(f"  [{dir_label}] {f}  ({size_mb:.0f} MB)")


if __name__ == "__main__":
    main()
