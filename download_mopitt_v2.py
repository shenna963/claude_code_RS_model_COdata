#!/usr/bin/env python3
"""
鲁棒下载脚本：逐个文件下载，带重试，跳过已完成文件
"""

import earthaccess
import os
import time

BASE_DIR = r"c:\Users\shenn\Desktop\AI大模型\mopitt_data"

# 任务: (concept_id, label, temporal, subdir)
TASKS = [
    # 11月 L3 格点 (小文件 ~25MB)
    ("C3442474619-LARC_CLOUD", "MOP03J V9 L3 Daily", ("2022-11-10", "2022-11-15"),
     "daily_20221110_15"),

    # 11月 L2 廓线 - 仅缺失的日期
    ("C3442475206-LARC_CLOUD", "MOP02T V9 L2 TIR", ("2022-11-10", "2022-11-11"),
     "daily_20221110_15"),
    ("C3442475206-LARC_CLOUD", "MOP02T V9 L2 TIR", ("2022-11-13", "2022-11-15"),
     "daily_20221110_15"),

    # 10月残余 L3 格点
    ("C3442474619-LARC_CLOUD", "MOP03J V9 L3 Daily", ("2022-10-01", "2022-10-02"),
     "daily_202210_remaining"),
    ("C3442474619-LARC_CLOUD", "MOP03J V9 L3 Daily", ("2022-10-30", "2022-10-30"),
     "daily_202210_remaining"),

    # 10月残余 L2 廓线
    ("C3442475206-LARC_CLOUD", "MOP02T V9 L2 TIR", ("2022-10-01", "2022-10-02"),
     "daily_202210_remaining"),
    ("C3442475206-LARC_CLOUD", "MOP02T V9 L2 TIR", ("2022-10-30", "2022-10-30"),
     "daily_202210_remaining"),
]


def download_single(url, dest_path, session):
    """下载单个文件，带断点续传/重试"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = session.get(url, stream=True, timeout=300)
            resp.raise_for_status()

            total = int(resp.headers.get("content-length", 0))
            downloaded = 0
            with open(dest_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)

            # 验证文件大小
            actual = os.path.getsize(dest_path)
            if total > 0 and actual < total * 0.99:
                raise IOError(f"Incomplete: {actual}/{total} bytes")

            return actual
        except Exception as e:
            print(f"    [{attempt+1}/{max_retries}] 失败: {e}")
            if os.path.exists(dest_path):
                os.remove(dest_path)
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
            else:
                raise


def main():
    print("登录 NASA Earthdata...")
    auth = earthaccess.login(strategy="environment")
    session = auth.get_session()
    print("登录成功!\n")

    for concept_id, label, temporal, subdir in TASKS:
        print(f"[{label}] {temporal[0]} ~ {temporal[1]}")

        results = earthaccess.search_data(
            concept_id=concept_id,
            temporal=temporal,
            count=-1,
        )
        if len(results) == 0:
            print(f"  无数据\n")
            continue

        print(f"  找到 {len(results)} 个文件")
        local_dir = os.path.join(BASE_DIR, subdir)
        os.makedirs(local_dir, exist_ok=True)

        for i, granule in enumerate(results, 1):
            fname = granule["umm"]["GranuleUR"]
            dest = os.path.join(local_dir, fname)

            # 跳过已完成文件（>10MB 视为完整）
            if os.path.exists(dest) and os.path.getsize(dest) > 10 * 1024 * 1024:
                size_mb = os.path.getsize(dest) / (1024 * 1024)
                print(f"  [{i}/{len(results)}] {fname} 已存在 ({size_mb:.0f} MB), 跳过")
                continue

            # 删除可能的不完整文件
            if os.path.exists(dest):
                os.remove(dest)

            # 获取下载 URL
            urls = [l["href"] for l in granule.get("links", [])
                    if "get data" in l.get("title", "").lower()
                    or l.get("rel", "") == "http://esipfed.org/ns/discovery/1.0/data#"]
            if not urls:
                print(f"  [{i}/{len(results)}] {fname} 无下载链接, 跳过")
                continue

            url = urls[0]
            print(f"  [{i}/{len(results)}] {fname} 下载中...", end=" ", flush=True)
            try:
                size = download_single(url, dest, session)
                print(f"完成 ({size/(1024*1024):.0f} MB)")
            except Exception as e:
                print(f"失败: {e}")

        print()

    print("全部下载任务完成!")


if __name__ == "__main__":
    main()
