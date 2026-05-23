#!/usr/bin/env python3
"""
将 MOPITT 分析图中的数据导出为 Excel 文件
每张图对应一个 Sheet，包含原始数值数据
"""

import h5py
import numpy as np
import pandas as pd
import os
import glob
from pathlib import Path

# ====== 配置 ======
DATA_DIR = r"c:\Users\shenn\Desktop\AI大模型\mopitt_data"
OUTPUT_EXCEL = r"c:\Users\shenn\Desktop\AI大模型\mopitt_data_tables.xlsx"

LON_MIN, LON_MAX = 60, 150
LAT_MIN, LAT_MAX = 0, 60
PRESSURE_LEVELS = [900, 800, 700, 600, 500, 400, 300, 200, 100]

# ====== 数据读取函数 (复用 analyze_mopitt.py 逻辑) ======

def read_mop02t(filepath):
    """读取 MOP02T Level 2 TIR 轨道数据"""
    with h5py.File(filepath, "r") as f:
        base = "/HDFEOS/SWATHS/MOP02/"
        df = base + "Data Fields/"
        gf = base + "Geolocation Fields/"

        co_profile = f[df + "RetrievedCOMixingRatioProfile"][:]     # (nTim, 9, 2)
        co_column  = f[df + "RetrievedCOTotalColumn"][:]             # (nTim, 2)
        co_surface = f[df + "RetrievedCOSurfaceMixingRatio"][:]     # (nTim, 2)
        apriori    = f[df + "APrioriCOMixingRatioProfile"][:]        # (nTim, 9, 2)
        lat = f[gf + "Latitude"][:]
        lon = f[gf + "Longitude"][:]

    valid = co_profile[:, 0, 0] > 0

    def _clean(arr):
        out = arr.copy().astype(float)
        if out.ndim == 2:
            out[~valid, :] = np.nan
        else:
            out[~valid] = np.nan
        return out

    return {
        "co_profile": _clean(co_profile),       # (nTim, 9, 2) [day, night]
        "co_column": _clean(co_column),         # (nTim, 2)
        "co_surface": _clean(co_surface),       # (nTim, 2)
        "apriori": apriori,
        "lat": _clean(lat),
        "lon": _clean(lon),
        "n_valid": valid.sum(),
        "filename": os.path.basename(filepath),
    }


def read_mop03(filepath):
    """读取 MOP03J / MOP03JM Level 3 格点数据"""
    with h5py.File(filepath, "r") as f:
        base = "/HDFEOS/GRIDS/MOP03/Data Fields/"

        def _g(name):
            try: return f[base + name][:]
            except KeyError: return None

        co_day   = _g("RetrievedCOMixingRatioProfileDay")
        co_night = _g("RetrievedCOMixingRatioProfileNight")
        col_day   = _g("RetrievedCOTotalColumnDay")
        col_night = _g("RetrievedCOTotalColumnNight")
        surf_day  = _g("RetrievedCOSurfaceMixingRatioDay")
        lon_arr = _g("Longitude")
        lat_arr = _g("Latitude")

    def _t(arr):
        if arr is not None:
            return np.transpose(arr, (1, 0, 2) if arr.ndim == 3 else (1, 0))
        return None

    co_day, co_night = _t(co_day), _t(co_night)
    col_day, col_night = _t(col_day), _t(col_night)
    surf_day = _t(surf_day)

    for arr in [co_day, co_night, col_day, col_night, surf_day]:
        if arr is not None:
            arr[arr <= 0] = np.nan

    return {
        "co_day": co_day, "co_night": co_night,
        "col_day": col_day, "col_night": col_night,
        "surf_day": surf_day,
        "lat": lat_arr, "lon": lon_arr,
        "filename": os.path.basename(filepath),
    }


def asia_mask_l2(data):
    return ((data["lat"] >= LAT_MIN) & (data["lat"] <= LAT_MAX) &
            (data["lon"] >= LON_MIN) & (data["lon"] <= LON_MAX) &
            ~np.isnan(data["lat"]))


def asia_slice_l3(data):
    lat_idx = (data["lat"] >= LAT_MIN) & (data["lat"] <= LAT_MAX)
    lon_idx = (data["lon"] >= LON_MIN) & (data["lon"] <= LON_MAX)
    return lat_idx, lon_idx, data["lat"][lat_idx], data["lon"][lon_idx]


# ====== Excel 写入辅助 ======

def write_sheet(writer, sheet_name, rows, description=""):
    """将 rows (list of dict) 写入 Excel sheet"""
    df = pd.DataFrame(rows)
    df.to_excel(writer, sheet_name=sheet_name, index=False)
    ws = writer.sheets[sheet_name]
    # 如果第一行是元数据描述，写在 A1
    if description:
        ws.insert_rows(1)
        ws.cell(row=1, column=1, value=description)
    # 自动调整列宽
    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=0)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 50)


# ====== Sheet 1-3: 月均数据 ======

def export_monthly(writer, monthly_files):
    """导出月均廓线和柱总量数据"""
    if not monthly_files:
        return
    data = read_mop03(monthly_files[0])
    lat_i, lon_i, lat_s, lon_s = asia_slice_l3(data)

    # --- Sheet: Monthly_Profile ---
    rows = []
    for ch, ch_label, field in [("Day", "Daytime", "co_day"), ("Night", "Nighttime", "co_night")]:
        co = data[field]
        if co is not None:
            sub = co[lat_i, :, :][:, lon_i, :]  # (nLat, nLon, 9)
            for i, p in enumerate(PRESSURE_LEVELS):
                lev = sub[:, :, i]
                rows.append({
                    "Channel": ch,
                    "Pressure_hPa": p,
                    "Mean_CO_ppbv": round(np.nanmean(lev), 2),
                    "Std_CO_ppbv": round(np.nanstd(lev), 2),
                    "Median_CO_ppbv": round(np.nanmedian(lev), 2),
                    "Min_CO_ppbv": round(np.nanmin(lev), 2),
                    "Max_CO_ppbv": round(np.nanmax(lev), 2),
                    "Valid_Pixels": int((~np.isnan(lev)).sum()),
                })
    write_sheet(writer, "1_Monthly_Profile", rows,
                "Fig1: Oct 2022 Monthly CO Vertical Profile (Asia 60-150E, 0-60N)")
    print("  [Sheet] 1_Monthly_Profile")

    # --- Sheet: Monthly_Column_Day ---
    col = data["col_day"]
    if col is not None:
        col_sub = col[lat_i, :][:, lon_i] * 1e-18
        _export_gridded(writer, "2_Monthly_Col_Day", lat_s, lon_s, col_sub,
                        "Fig2: Oct 2022 Monthly CO Total Column Daytime (x10^18 molec/cm2)")
    print("  [Sheet] 2_Monthly_Col_Day")

    # --- Sheet: Monthly_Column_Night ---
    col_n = data["col_night"]
    if col_n is not None:
        col_n_sub = col_n[lat_i, :][:, lon_i] * 1e-18
        _export_gridded(writer, "3_Monthly_Col_Night", lat_s, lon_s, col_n_sub,
                        "Fig3: Oct 2022 Monthly CO Total Column Nighttime (x10^18 molec/cm2)")
    print("  [Sheet] 3_Monthly_Col_Night")


def _export_gridded(writer, sheet_name, lat_arr, lon_arr, data_2d, description):
    """导出格点数据为 matrix 形式 (lat rows x lon cols)"""
    # data_2d: (nLat, nLon)
    df = pd.DataFrame(data_2d, index=[f"{v:.1f}N" for v in lat_arr],
                      columns=[f"{v:.1f}E" for v in lon_arr])
    df.index.name = "Latitude"
    df.columns.name = "Longitude"
    df.to_excel(writer, sheet_name=sheet_name)
    ws = writer.sheets[sheet_name]
    ws.insert_rows(1)
    ws.cell(row=1, column=1, value=description)
    print(f"  [Sheet] {sheet_name}")


# ====== Sheet 4-12: Level 2 轨道数据 ======

def export_l2_profiles(writer, l2_files):
    """按时间段导出 L2 垂直廓线数据"""
    periods = {
        "4_L2_Profile_Sep_Day":   ([f for f in l2_files if "202209" in f], "day"),
        "5_L2_Profile_Sep_Night": ([f for f in l2_files if "202209" in f], "night"),
        "6_L2_Profile_Oct_Day":   ([f for f in l2_files if "202210" in f], "day"),
        "7_L2_Profile_Oct_Night": ([f for f in l2_files if "202210" in f], "night"),
        "8_L2_Profile_Nov_Day":   ([f for f in l2_files if "202211" in f], "day"),
        "9_L2_Profile_Nov_Night": ([f for f in l2_files if "202211" in f], "night"),
    }

    for sheet_name, (files, channel) in periods.items():
        ch_idx = 0 if channel == "day" else 1
        all_rows = []
        for f in sorted(files):
            try:
                d = read_mop02t(f)
                mask = asia_mask_l2(d)
                prof = d["co_profile"][mask, :, ch_idx]
                fname = d["filename"]
                date_str = fname[7:17]
                n = prof.shape[0]
                if n < 10:
                    continue
                for i, p in enumerate(PRESSURE_LEVELS):
                    lev = prof[:, i]
                    all_rows.append({
                        "Date": date_str,
                        "File": fname,
                        "Pressure_hPa": p,
                        "Mean_CO_ppbv": round(np.nanmean(lev), 2),
                        "Std_CO_ppbv": round(np.nanstd(lev), 2),
                        "Median_CO_ppbv": round(np.nanmedian(lev), 2),
                        "N_Retrievals": n,
                    })
            except Exception as e:
                print(f"    Warning: skip {f}: {e}")

        if all_rows:
            write_sheet(writer, sheet_name, all_rows,
                        f"L2 Vertical Profile ({channel.capitalize()}) — Asia region")
            print(f"  [Sheet] {sheet_name}")

    # --- L2 Column Scatter sheets ---
    scatter_configs = {
        "10_L2_Column_Sep": [f for f in l2_files if "202209" in f],
        "11_L2_Column_Oct": [f for f in l2_files if "202210" in f],
        "12_L2_Column_Nov": [f for f in l2_files if "202211" in f],
    }

    for sheet_name, files in scatter_configs.items():
        rows = []
        for f in sorted(files):
            try:
                d = read_mop02t(f)
                mask = asia_mask_l2(d)
                n = mask.sum()
                if n > 5000:  # 降采样，避免 Excel 过大
                    rng = np.random.default_rng(42)
                    idx = rng.choice(np.where(mask)[0], 5000, replace=False)
                    mask = np.zeros_like(mask, dtype=bool)
                    mask[idx] = True
                for ch, ch_label in enumerate(["Day", "Night"]):
                    lon_v = d["lon"][mask]
                    lat_v = d["lat"][mask]
                    col_v = d["co_column"][mask, ch] * 1e-18
                    surf_v = d["co_surface"][mask, ch]
                    for j in range(len(lon_v)):
                        if not np.isnan(col_v[j]):
                            rows.append({
                                "Date": d["filename"][7:17],
                                "File": d["filename"],
                                "Channel": ch_label,
                                "Longitude": round(float(lon_v[j]), 4),
                                "Latitude": round(float(lat_v[j]), 4),
                                "CO_Column_x1e18_molec_cm2": round(float(col_v[j]), 4),
                                "CO_Surface_ppbv": round(float(surf_v[j]), 2),
                            })
            except Exception as e:
                print(f"    Warning: skip {f}: {e}")

        if rows:
            write_sheet(writer, sheet_name, rows,
                        "L2 Column Scatter Data — Asia region (5k points max per file)")
            print(f"  [Sheet] {sheet_name}")


# ====== Sheet 13-18: Level 3 日平均数据 ======

def export_l3_daily(writer, l3_files):
    """导出 L3 日平均数据"""
    groups = {"Sep": "202209", "Oct": "202210", "Nov": "202211"}

    for grp, pat in groups.items():
        files = [f for f in l3_files if pat in f]
        if not files:
            continue
        data = read_mop03(files[0])
        lat_i, lon_i, lat_s, lon_s = asia_slice_l3(data)
        date_str = os.path.basename(files[0])[7:15]

        # --- Profile ---
        profile_num = {"Sep": "13", "Oct": "14", "Nov": "15"}
        rows = []
        for ch, field in [("Day", "co_day"), ("Night", "co_night")]:
            co = data[field]
            if co is not None:
                sub = co[lat_i, :, :][:, lon_i, :]
                for i, p in enumerate(PRESSURE_LEVELS):
                    lev = sub[:, :, i]
                    rows.append({
                        "Channel": ch,
                        "Pressure_hPa": p,
                        "Mean_CO_ppbv": round(np.nanmean(lev), 2),
                        "Std_CO_ppbv": round(np.nanstd(lev), 2),
                        "Median_CO_ppbv": round(np.nanmedian(lev), 2),
                    })
        sheet = f"{profile_num[grp]}_L3_Profile_{date_str}"
        write_sheet(writer, sheet, rows,
                    f"L3 Gridded Profile ({date_str}) — Asia region")
        print(f"  [Sheet] {sheet}")

        # --- Column Map ---
        col_num = {"Sep": "16", "Oct": "17", "Nov": "18"}
        for ch, field in [("Day", "col_day"), ("Night", "col_night")]:
            col = data[field]
            if col is not None:
                col_sub = col[lat_i, :][:, lon_i] * 1e-18
                sheet_c = f"{col_num[grp]}_L3_Column_{date_str}_{ch}"
                _export_gridded(writer, sheet_c, lat_s, lon_s, col_sub,
                                f"L3 Column Map {ch} ({date_str}) — x10^18 molec/cm2")
                print(f"  [Sheet] {sheet_c}")


# ====== Sheet 19: 综合对比 ======

def export_summary(writer, monthly_files, l2_files):
    """导出综合对比数据"""
    rows = []

    # L3 Monthly
    if monthly_files:
        data_m = read_mop03(monthly_files[0])
        lat_i, lon_i, _, _ = asia_slice_l3(data_m)
        for ch, field, label in [("Day", "co_day", "L3_Monthly_Oct_Day"),
                                  ("Night", "co_night", "L3_Monthly_Oct_Night")]:
            co = data_m[field]
            if co is not None:
                sub = co[lat_i, :, :][:, lon_i, :]
                for i, p in enumerate(PRESSURE_LEVELS):
                    lev = sub[:, :, i]
                    rows.append({
                        "Source": label,
                        "Pressure_hPa": p,
                        "Mean_CO_ppbv": round(np.nanmean(lev), 2),
                        "Std_CO_ppbv": round(np.nanstd(lev), 2),
                    })

    # L2 Sep average
    l2_profs = []
    for f in l2_files:
        if "202209" in f:
            try:
                d = read_mop02t(f)
                mask = asia_mask_l2(d)
                prof = d["co_profile"][mask, :, 0]
                if prof.shape[0] > 100:
                    l2_profs.append(np.nanmean(prof, axis=0))
            except:
                pass
    if l2_profs:
        l2_mean = np.nanmean(np.array(l2_profs), axis=0)
        l2_std = np.nanstd(np.array(l2_profs), axis=0)
        for i, p in enumerate(PRESSURE_LEVELS):
            rows.append({
                "Source": "L2_TIR_Sep_Mean_Day",
                "Pressure_hPa": p,
                "Mean_CO_ppbv": round(float(l2_mean[i]), 2),
                "Std_CO_ppbv": round(float(l2_std[i]), 2),
            })

    write_sheet(writer, "19_Summary_Comparison", rows,
                "Fig19: Summary Comparison — L2 vs L3 Profiles (Asia)")
    print("  [Sheet] 19_Summary_Comparison")


# ====== Sheet 20: 地表 CO 分布 ======

def export_surface(writer, monthly_files):
    """导出地表 CO 格点数据"""
    if not monthly_files:
        return
    data = read_mop03(monthly_files[0])
    lat_i, lon_i, lat_s, lon_s = asia_slice_l3(data)
    surf = data["surf_day"]
    if surf is not None:
        surf_sub = surf[lat_i, :][:, lon_i]
        _export_gridded(writer, "20_Surface_CO_Monthly", lat_s, lon_s, surf_sub,
                        "Fig Summary: Surface CO (ppbv) — Oct 2022 Monthly Mean, Asia")
    print("  [Sheet] 20_Surface_CO_Monthly")


# ====== Sheet 21: 数据概览 ======

def export_overview(writer, l2_files, l3_files, monthly_files):
    """导出数据文件清单和统计摘要"""
    rows = []
    for f in sorted(l2_files + l3_files + monthly_files):
        fname = os.path.basename(f)
        size_mb = os.path.getsize(f) / (1024 * 1024)
        rel_dir = os.path.relpath(os.path.dirname(f), DATA_DIR)
        if "MOP02T" in fname:
            ptype = "Level 2 (TIR Swath)"
        elif "MOP03JM" in fname:
            ptype = "Level 3 (Monthly Grid)"
        elif "MOP03J" in fname:
            ptype = "Level 3 (Daily Grid)"
        else:
            ptype = "Unknown"
        rows.append({
            "Product": ptype,
            "Filename": fname,
            "Directory": rel_dir,
            "Size_MB": round(size_mb, 1),
        })

    write_sheet(writer, "21_Data_Inventory", rows,
                "MOPITT Data Inventory — All downloaded files")
    print("  [Sheet] 21_Data_Inventory")


# ====== 主流程 ======

def main():
    l2_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*MOP02T*.he5"), recursive=True))
    l3_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*MOP03J-*.he5"), recursive=True))
    monthly_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*MOP03JM*.he5"), recursive=True))

    print(f"导出 MOPITT 数据到: {OUTPUT_EXCEL}")
    print(f"源数据: {len(l2_files)} L2 + {len(l3_files)} L3 + {len(monthly_files)} Monthly = {len(l2_files)+len(l3_files)+len(monthly_files)} files\n")

    with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl") as writer:
        print("--- 月均数据 ---")
        export_monthly(writer, monthly_files)

        print("\n--- Level 2 轨道数据 ---")
        export_l2_profiles(writer, l2_files)

        print("\n--- Level 3 日平均数据 ---")
        export_l3_daily(writer, l3_files)

        print("\n--- 综合对比 ---")
        export_summary(writer, monthly_files, l2_files)

        print("\n--- 地表CO ---")
        export_surface(writer, monthly_files)

        print("\n--- 数据清单 ---")
        export_overview(writer, l2_files, l3_files, monthly_files)

    total_mb = os.path.getsize(OUTPUT_EXCEL) / (1024 * 1024)
    print(f"\n{'='*60}")
    print(f"导出完成! {OUTPUT_EXCEL} ({total_mb:.1f} MB)")
    print(f"共 21 个 Sheet")


if __name__ == "__main__":
    main()
