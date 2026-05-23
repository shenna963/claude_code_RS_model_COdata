#!/usr/bin/env python3
"""
导出 Level 2 (MOP02T) 全部轨道数据点到 Excel，不降采样
每个时间段一个 Sheet，包含所有检索点的 CO 柱总量、地表CO、经纬度、质量标记
"""

import h5py
import numpy as np
import pandas as pd
import os
import glob

DATA_DIR = r"c:\Users\shenn\Desktop\AI大模型\mopitt_data"
OUTPUT_EXCEL = r"c:\Users\shenn\Desktop\AI大模型\mopitt_l2_full_data.xlsx"

LON_MIN, LON_MAX = 60, 150
LAT_MIN, LAT_MAX = 0, 60
PRESSURE_LEVELS = [900, 800, 700, 600, 500, 400, 300, 200, 100]


def read_mop02t_full(filepath):
    """读取 MOP02T 全部数据字段"""
    with h5py.File(filepath, "r") as f:
        base = "/HDFEOS/SWATHS/MOP02/"
        df = base + "Data Fields/"
        gf = base + "Geolocation Fields/"

        co_profile = f[df + "RetrievedCOMixingRatioProfile"][:]     # (nTim, 9, 2)
        co_column  = f[df + "RetrievedCOTotalColumn"][:]             # (nTim, 2)
        co_surface = f[df + "RetrievedCOSurfaceMixingRatio"][:]     # (nTim, 2)
        apriori    = f[df + "APrioriCOMixingRatioProfile"][:]

        dofs = f[df + "DegreesofFreedomforSignal"][:]
        sza  = f[df + "SolarZenithAngle"][:]
        sza_flag = f[df + "SurfaceIndex"][:]
        cloud_desc = f[df + "CloudDescription"][:]
        swath_idx  = f[df + "SwathIndex"][:]

        lat  = f[gf + "Latitude"][:]
        lon  = f[gf + "Longitude"][:]
        time = f[gf + "Time"][:]

    valid = co_profile[:, 0, 0] > 0

    def _clean(arr):
        out = arr.copy().astype(float)
        if out.ndim >= 2:
            out[~valid, :] = np.nan
        else:
            out[~valid] = np.nan
        return out

    return {
        "co_profile": _clean(co_profile),
        "co_column": _clean(co_column),
        "co_surface": _clean(co_surface),
        "apriori": apriori,
        "dofs": _clean(dofs),
        "sza": _clean(sza),
        "surface_idx": sza_flag,
        "cloud_desc": cloud_desc,
        "swath_idx": swath_idx,
        "lat": _clean(lat),
        "lon": _clean(lon),
        "time": time,
        "valid": valid,
        "n_total": len(lat),
        "n_valid": valid.sum(),
        "filename": os.path.basename(filepath),
    }


def export_file_to_sheet(data, writer, sheet_name):
    """将一个 L2 文件的所有亚洲区域数据写入 sheet"""
    mask = ((data["lat"] >= LAT_MIN) & (data["lat"] <= LAT_MAX) &
            (data["lon"] >= LON_MIN) & (data["lon"] <= LON_MAX) &
            ~np.isnan(data["lat"]))

    n_asia = mask.sum()
    print(f"    Asia retrievals: {n_asia} / {data['n_total']} total ({data['n_valid']} valid worldwide)")

    rows = []
    for ch, ch_label in enumerate(["Day", "Night"]):
        for i in np.where(mask)[0]:
            if np.isnan(data["co_column"][i, ch]):
                continue
            row = {
                "Channel": ch_label,
                "Longitude": round(float(data["lon"][i]), 4),
                "Latitude": round(float(data["lat"][i]), 4),
                "CO_TotalColumn_x1e18_molec_cm2": round(float(data["co_column"][i, ch] * 1e-18), 4),
                "CO_Surface_ppbv": round(float(data["co_surface"][i, ch]), 2),
                "DOFS": round(float(data["dofs"][i]), 3),
                "SolarZenithAngle_deg": round(float(data["sza"][i]), 1),
                "CloudDescription": int(data["cloud_desc"][i]),
                "SurfaceIndex": int(data["surface_idx"][i]),
            }
            # 添加9层廓线
            for lev_i, p in enumerate(PRESSURE_LEVELS):
                row[f"CO_{p}hPa_ppbv"] = round(float(data["co_profile"][i, lev_i, ch]), 2)
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_excel(writer, sheet_name=sheet_name, index=False)
    return len(rows)


def main():
    l2_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*MOP02T*.he5"), recursive=True))
    print(f"Level 2 files: {len(l2_files)}")
    print(f"Output: {OUTPUT_EXCEL}\n")

    total_rows = 0

    with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl") as writer:
        for f in l2_files:
            fname = os.path.basename(f)
            date_str = fname[7:17]
            print(f"[{date_str}] {fname}")
            data = read_mop02t_full(f)

            # Sheet name: date_YYYYMMDD (max 31 chars)
            sheet = date_str.replace("-", "")[:31]
            n = export_file_to_sheet(data, writer, sheet)
            total_rows += n
            print(f"    -> {n} rows written\n")

        # Overview sheet
        overview_rows = []
        for f in l2_files:
            fname = os.path.basename(f)
            d = read_mop02t_full(f)
            mask = (d["lat"] >= LAT_MIN) & (d["lat"] <= LAT_MAX) & \
                   (d["lon"] >= LON_MIN) & (d["lon"] <= LON_MAX) & ~np.isnan(d["lat"])
            overview_rows.append({
                "Filename": fname,
                "Date": fname[7:17],
                "Total_Retrievals": d["n_total"],
                "Valid_Worldwide": d["n_valid"],
                "Asia_Retrievals": int(mask.sum()),
                "Size_MB": round(os.path.getsize(f) / (1024 * 1024), 1),
            })
        overview_rows.append({
            "Filename": "TOTAL",
            "Date": "",
            "Total_Retrievals": "",
            "Valid_Worldwide": "",
            "Asia_Retrievals": "",
            "Size_MB": round(sum(os.path.getsize(f) for f in l2_files) / (1024 * 1024), 1),
        })
        pd.DataFrame(overview_rows).to_excel(writer, sheet_name="0_Overview", index=False)
        print("[Overview] 15 files summary")

    size_mb = os.path.getsize(OUTPUT_EXCEL) / (1024 * 1024)
    print(f"\n{'='*60}")
    print(f"Export complete: {OUTPUT_EXCEL} ({size_mb:.1f} MB)")
    print(f"Total rows (Asia, Day+Night): {total_rows}")
    print(f"16 sheets: 0_Overview + 15 daily files")


if __name__ == "__main__":
    main()
