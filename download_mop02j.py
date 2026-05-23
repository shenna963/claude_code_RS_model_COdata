#!/usr/bin/env python3
"""下载 MOP02J (TIR+NIR 联合反演) 数据 — 仅 Sep/Nov 12-13 + Oct全部4天"""

import earthaccess, os

BASE = r"c:\Users\shenn\Desktop\AI大模型\mopitt_data"
CID = "C3442474043-LARC_CLOUD"

TASKS = [
    ("2022-09-12", "2022-09-13", "daily_20220910_15"),
    ("2022-10-01", "2022-10-02", "daily_202210_remaining"),
    ("2022-10-30", "2022-10-31", "daily_202210_remaining"),
    ("2022-11-12", "2022-11-13", "daily_20221110_15"),
]

auth = earthaccess.login(strategy="environment")
for start, end, subdir in TASKS:
    local = os.path.join(BASE, subdir)
    os.makedirs(local, exist_ok=True)
    results = earthaccess.search_data(concept_id=CID, temporal=(start, end), count=-1)
    new = []
    for g in results:
        fname = g["umm"]["GranuleUR"]
        dest = os.path.join(local, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 10*1024*1024:
            print(f"  跳过(已存在): {fname}")
        else:
            if os.path.exists(dest): os.remove(dest)
            new.append(g)

    if new:
        print(f"[{start}~{end}] 下载 {len(new)} 个文件 -> {subdir}")
        for g in new:
            fname = g["umm"]["GranuleUR"]
            print(f"  {fname} ...", end=" ", flush=True)
            try:
                earthaccess.download([g], local_path=local, threads=1)
                sz = os.path.getsize(os.path.join(local, fname))/(1024*1024)
                print(f"{sz:.0f} MB")
            except Exception as e:
                print(f"失败: {e}")
    else:
        print(f"[{start}~{end}] 全部已存在")

print("MOP02J download complete!")
