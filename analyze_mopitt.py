#!/usr/bin/env python3
"""
MOPITT CO 数据分析脚本
- Level 2 (MOP02T) 轨道数据：CO垂直廓线(9层, 日/夜)、柱总量
- Level 3 (MOP03J/MOP03JM) 格点数据：CO垂直廓线(9层, 日/夜)、柱总量
- 绘制亚洲区域CO垂直廓线、柱浓度空间分布
"""

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
import os
import glob

# ====== 配置 ======
DATA_DIR = r"c:\Users\shenn\Desktop\AI大模型\mopitt_data"
OUTPUT_DIR = r"c:\Users\shenn\Desktop\AI大模型\mopitt_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 亚洲范围
LON_MIN, LON_MAX = 60, 150
LAT_MIN, LAT_MAX = 0, 60

# 压强层 (hPa, 1000→100 对应高空→近地面)
PRESSURE_L2_PROF = np.array([900, 800, 700, 600, 500, 400, 300, 200, 100])
PRESSURE_L2_KERN = np.array([1000, 900, 800, 700, 600, 500, 400, 300, 200, 100])


# ====== Level 2 (MOP02T) 读取 ======
def read_mop02t(filepath):
    """
    读取 MOP02T Level 2 TIR 轨道数据
    返回: 日间/夜间分量的CO廓线、柱总量、地表CO、经纬度、压强
    """
    with h5py.File(filepath, "r") as f:
        base = "/HDFEOS/SWATHS/MOP02/"
        df = base + "Data Fields/"
        gf = base + "Geolocation Fields/"

        # RetrievedCOMixingRatioProfile: (nTimes, 9, 2)
        #   axis=2: [Day, Night]
        co_profile = f[df + "RetrievedCOMixingRatioProfile"][:]

        # RetrievedCOTotalColumn: (nTimes, 2) [Day, Night]
        co_column  = f[df + "RetrievedCOTotalColumn"][:]

        # RetrievedCOSurfaceMixingRatio: (nTimes, 2)
        co_surface = f[df + "RetrievedCOSurfaceMixingRatio"][:]

        # APrioriCOMixingRatioProfile: (nTimes, 9, 2)
        apriori    = f[df + "APrioriCOMixingRatioProfile"][:]

        # RetrievalAveragingKernelMatrix: (nTimes, 10, 10) — uses Pressure2 grid
        try:
            avg_kernel = f[df + "RetrievalAveragingKernelMatrix"][:]
        except KeyError:
            avg_kernel = None

        # DegreesOfFreedomForSignal: (nTimes,)
        try:
            dofs = f[df + "DegreesofFreedomforSignal"][:]
        except KeyError:
            dofs = np.ones(co_column.shape[0])

        # Geolocation
        lat  = f[gf + "Latitude"][:]
        lon  = f[gf + "Longitude"][:]
        time = f[gf + "Time"][:]        # TAI seconds since 1993-01-01
        sza  = f[df + "SolarZenithAngle"][:]  # 用于区分日/夜

    # 质量筛选: 有效CO廓线
    valid = co_profile[:, 0, 0] > 0  # Daytime first level > 0

    def _apply_mask(arr):
        """安全地对(..., 2)或(...)形状数组应用valid mask"""
        if arr.ndim >= 2:
            out = arr.copy()
            out[~valid, :] = np.nan if arr.ndim == 2 else np.nan
        else:
            out = arr.copy().astype(float)
            out[~valid] = np.nan
        return out

    co_profile_clean = co_profile.copy()
    co_profile_clean[~valid, :, :] = np.nan
    co_column_clean = co_column.copy().astype(float)
    co_column_clean[~valid, :] = np.nan
    co_surface_clean = co_surface.copy().astype(float)
    co_surface_clean[~valid, :] = np.nan
    dofs_clean = dofs.copy().astype(float)
    dofs_clean[~valid] = np.nan
    lat_clean = lat.copy().astype(float)
    lat_clean[~valid] = np.nan
    lon_clean = lon.copy().astype(float)
    lon_clean[~valid] = np.nan

    return {
        "co_profile": co_profile_clean,   # (nTim, 9, 2) [Day, Night]
        "co_column": co_column_clean,     # (nTim, 2)
        "co_surface": co_surface_clean,   # (nTim, 2)
        "apriori": apriori,
        "avg_kernel": avg_kernel,
        "dofs": dofs_clean,
        "lat": lat_clean,
        "lon": lon_clean,
        "time": time,
        "sza": sza,
        "pressure": PRESSURE_L2_PROF,
        "pressure_kernel": PRESSURE_L2_KERN,
        "n_retrievals": valid.sum(),
        "filename": os.path.basename(filepath),
    }


def read_mop03(filepath):
    """读取 Level 3 格点数据 (MOP03J 日平均 / MOP03JM 月均)"""
    with h5py.File(filepath, "r") as f:
        base = "/HDFEOS/GRIDS/MOP03/Data Fields/"

        def _get(name):
            try:
                return f[base + name][:]
            except KeyError:
                return None

        co_day   = _get("RetrievedCOMixingRatioProfileDay")
        co_night = _get("RetrievedCOMixingRatioProfileNight")
        col_day   = _get("RetrievedCOTotalColumnDay")
        col_night = _get("RetrievedCOTotalColumnNight")
        surf_day  = _get("RetrievedCOSurfaceMixingRatioDay")

        lon_arr = f[base + "Longitude"][:]
        lat_arr = f[base + "Latitude"][:]

    # 转置为 [Lat, Lon, ...] 方便索引
    def _transpose(arr):
        if arr is not None:
            return np.transpose(arr, (1, 0, 2) if arr.ndim == 3 else (1, 0))
        return None

    co_day   = _transpose(co_day)    # (180, 360, 9)
    co_night = _transpose(co_night)
    col_day   = _transpose(col_day)   # (180, 360)
    col_night = _transpose(col_night)
    surf_day  = _transpose(surf_day)

    for arr in [co_day, co_night, col_day, col_night, surf_day]:
        if arr is not None:
            arr[arr <= 0] = np.nan

    return {
        "co_day": co_day, "co_night": co_night,
        "col_day": col_day, "col_night": col_night,
        "surf_day": surf_day,
        "lat": lat_arr, "lon": lon_arr,
        "pressure": np.array([900, 800, 700, 600, 500, 400, 300, 200, 100]),
        "filename": os.path.basename(filepath),
    }


# ====== 区域筛选 ======
def asia_mask_l2(data):
    """返回亚洲区域valid点的布尔索引"""
    return ((data["lat"] >= LAT_MIN) & (data["lat"] <= LAT_MAX) &
            (data["lon"] >= LON_MIN) & (data["lon"] <= LON_MAX) &
            ~np.isnan(data["lat"]))


def asia_slice_l3(data):
    """返回 L3 数据在亚洲区域的切片"""
    lat = data["lat"]
    lon = data["lon"]
    lat_idx = (lat >= LAT_MIN) & (lat <= LAT_MAX)
    lon_idx = (lon >= LON_MIN) & (lon <= LON_MAX)
    return lat_idx, lon_idx, lat[lat_idx], lon[lon_idx]


# ====== 可视化 ======
def plot_l2_profiles(datasets_l2, labels, title, out_name, channel="day"):
    """Level 2 垂直廓线 (多条对比)"""
    ch = 0 if channel == "day" else 1
    fig, ax = plt.subplots(figsize=(7, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(datasets_l2), 3)))

    for i, (data, label) in enumerate(zip(datasets_l2, labels)):
        mask = asia_mask_l2(data)
        prof = data["co_profile"][mask, :, ch]
        n = prof.shape[0]
        if n < 10:
            continue
        mean_prof = np.nanmean(prof, axis=0)
        std_prof  = np.nanstd(prof, axis=0)
        press = data["pressure"]

        ax.plot(mean_prof, press, "s-", color=colors[i % len(colors)],
                linewidth=2, markersize=4, label=f"{label} (N={n})")
        ax.fill_betweenx(press, mean_prof - std_prof, mean_prof + std_prof,
                         color=colors[i % len(colors)], alpha=0.12)

    ax.set_ylim(100, 950)
    ax.invert_yaxis()
    ax.set_xlabel("CO Mixing Ratio (ppbv)", fontsize=12)
    ax.set_ylabel("Pressure (hPa)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, out_name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  保存: {os.path.basename(path)}")


def plot_l3_profile(data_l3, title, out_name):
    """Level 3 垂直廓线 (日/夜对比)"""
    lat_i, lon_i, lat_s, lon_s = asia_slice_l3(data_l3)

    fig, ax = plt.subplots(figsize=(7, 8))
    press = data_l3["pressure"]

    for field, label, ls, color in [
        ("co_day", "Daytime", "-", "#c0392b"),
        ("co_night", "Nighttime", "--", "#2980b9"),
    ]:
        co = data_l3[field]
        if co is not None:
            sub = co[lat_i, :, :][:, lon_i, :]  # (nLat_asia, nLon_asia, 9)
            mean_2d = np.nanmean(sub, axis=(0, 1))
            std_2d  = np.nanstd(sub.reshape(-1, sub.shape[-1]), axis=0)
            ax.plot(mean_2d, press, ls, color=color, linewidth=2.5,
                    label=f"{label} ($\\bar{{x}}$={np.nanmean(mean_2d):.0f} ppbv)")
            ax.fill_betweenx(press, mean_2d - std_2d, mean_2d + std_2d,
                             color=color, alpha=0.1)

    ax.set_ylim(100, 950)
    ax.invert_yaxis()
    ax.set_xlabel("CO Mixing Ratio (ppbv)", fontsize=12)
    ax.set_ylabel("Pressure (hPa)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, out_name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  保存: {os.path.basename(path)}")


def plot_column_map(data_l3, field, title, out_name, vmin=1.0, vmax=3.0):
    """L3 柱总量空间分布"""
    lat_i, lon_i, lat_s, lon_s = asia_slice_l3(data_l3)
    col = data_l3[field]
    if col is None:
        return

    data_2d = col[lat_i, :][:, lon_i] * 1e-18  # → ×10¹⁸ molec/cm²

    fig = plt.figure(figsize=(12, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX])
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle="--", alpha=0.4)
    ax.add_feature(cfeature.OCEAN, facecolor="#eef2f6", alpha=0.3)

    im = ax.pcolormesh(lon_s, lat_s, data_2d, cmap="Spectral_r",
                       shading="auto", vmin=vmin, vmax=vmax,
                       transform=ccrs.PlateCarree())

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
    gl.top_labels = False; gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([60, 80, 100, 120, 140])
    gl.ylocator = mticker.FixedLocator([0, 15, 30, 45, 60])

    cbar = plt.colorbar(im, ax=ax, shrink=0.75, pad=0.04)
    cbar.set_label("CO Total Column ($\\times 10^{18}$ molec/cm$^2$)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, out_name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  保存: {os.path.basename(path)}")


def plot_l2_column_scatter(datasets_l2, labels, title, out_name, channel="day"):
    """L2 柱总量散点图"""
    ch = 0 if channel == "day" else 1
    fig = plt.figure(figsize=(12, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX])
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle="--", alpha=0.4)
    ax.add_feature(cfeature.OCEAN, facecolor="#eef2f6", alpha=0.3)

    lons_all, lats_all, cols_all = [], [], []
    for data in datasets_l2:
        mask = asia_mask_l2(data)
        n_pts = mask.sum()
        if n_pts > 20000:  # 降采样防止过密
            idx = np.random.choice(np.where(mask)[0], 20000, replace=False)
            mask = np.zeros_like(mask, dtype=bool)
            mask[idx] = True
        lons_all.append(data["lon"][mask])
        lats_all.append(data["lat"][mask])
        cols_all.append(data["co_column"][mask, ch])

    if lons_all:
        lon_all = np.concatenate(lons_all)
        lat_all = np.concatenate(lats_all)
        col_all = np.concatenate(cols_all)
        sc = ax.scatter(lon_all, lat_all, c=col_all * 1e-18, s=2, alpha=0.5,
                        cmap="Spectral_r", vmin=1.0, vmax=3.5,
                        transform=ccrs.PlateCarree())
        cbar = plt.colorbar(sc, ax=ax, shrink=0.75, pad=0.04)
        cbar.set_label("CO Total Column ($\\times 10^{18}$ molec/cm$^2$)", fontsize=11)

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
    gl.top_labels = False; gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([60, 80, 100, 120, 140])
    gl.ylocator = mticker.FixedLocator([0, 15, 30, 45, 60])
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, out_name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  保存: {os.path.basename(path)}")


# ====== 主流程 ======
def main():
    print("=" * 60)
    print("MOPITT CO 数据分析")
    print("=" * 60)

    l2_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*MOP02T*.he5"), recursive=True))
    l3_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*MOP03J-*.he5"), recursive=True))
    monthly_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*MOP03JM*.he5"), recursive=True))

    print(f"Level 2 (MOP02T): {len(l2_files)} files")
    print(f"Level 3 (MOP03J): {len(l3_files)} files")
    print(f"Level 3 (MOP03JM): {len(monthly_files)} files")

    # ========== 1. 月均 ==========
    print("\n[1/4] 2022年10月月均 (MOP03JM)")
    for f in monthly_files:
        d = read_mop03(f)
        plot_l3_profile(d, "MOPITT CO Vertical Profile\nMonthly Mean Oct 2022, Asia",
                        "fig1_monthly_profile.png")
        plot_column_map(d, "col_day",
                        "MOPITT CO Total Column (Day) — Oct 2022 Monthly Mean",
                        "fig2_monthly_col_day.png")
        plot_column_map(d, "col_night",
                        "MOPITT CO Total Column (Night) — Oct 2022 Monthly Mean",
                        "fig3_monthly_col_night.png")

    # ========== 2. L2 廓线 ==========
    print("\n[2/4] Level 2 垂直廓线 (MOP02T)")
    periods = {
        "Sep_10-15": [f for f in l2_files if "202209" in f],
        "Oct_1-2,30": [f for f in l2_files if "202210" in f],
        "Nov_10-15": [f for f in l2_files if "202211" in f],
    }
    for pname, files in periods.items():
        if not files:
            continue
        datasets = []
        labels_ = []
        for f in sorted(files):
            try:
                d = read_mop02t(f)
                datasets.append(d)
                labels_.append(os.path.basename(f)[7:17])
            except Exception as e:
                print(f"  读取失败 {os.path.basename(f)}: {e}")

        if datasets:
            for ch, ch_label in [("day", "Daytime"), ("night", "Nighttime")]:
                plot_l2_profiles(datasets, labels_,
                                 f"MOPITT CO Vertical Profiles (L2 TIR, {ch_label})\n{pname} 2022, Asia",
                                 f"fig_l2_profile_{pname}_{ch}.png")
            plot_l2_column_scatter(datasets, labels_,
                                   f"MOPITT CO Total Column (L2 TIR, Daytime)\n{pname} 2022, Asia",
                                   f"fig_l2_column_{pname}_day.png")

    # ========== 3. L3 日平均 ==========
    print("\n[3/4] Level 3 日平均 (MOP03J)")
    l3_groups = {"Sep": "202209", "Oct": "202210", "Nov": "202211"}
    for grp, pat in l3_groups.items():
        files = [f for f in l3_files if pat in f]
        if files:
            d = read_mop03(files[0])
            date_str = os.path.basename(files[0])[7:15]
            plot_l3_profile(d, f"MOPITT CO Vertical Profile (L3 Gridded)\n{date_str}, Asia",
                            f"fig_l3_profile_{date_str}.png")
            plot_column_map(d, "col_day",
                            f"MOPITT CO Total Column (L3 Gridded, Day)\n{date_str}, Asia",
                            f"fig_l3_column_{date_str}.png")

    # ========== 4. 综合对比 ==========
    print("\n[4/4] 综合对比")
    _comparison_figure(monthly_files, l2_files)

    print(f"\n{'='*60}")
    print(f"完成! 图片保存在: {OUTPUT_DIR}")
    print(f"共生成 {len(os.listdir(OUTPUT_DIR))} 张图片")


def _comparison_figure(monthly_files, l2_files):
    """综合对比图：L2廓线范围 vs L3月均廓线 + 地表CO分布"""
    fig = plt.figure(figsize=(15, 6))

    # Panel A: Surface CO (L3 monthly)
    ax1 = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
    if monthly_files:
        data_m = read_mop03(monthly_files[0])
        lat_i, lon_i, lat_s, lon_s = asia_slice_l3(data_m)
        surf = data_m["surf_day"]
        if surf is not None:
            surf_sub = surf[lat_i, :][:, lon_i]
            ax1.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX])
            ax1.add_feature(cfeature.COASTLINE, linewidth=0.8)
            ax1.add_feature(cfeature.BORDERS, linewidth=0.4, linestyle="--", alpha=0.4)
            im = ax1.pcolormesh(lon_s, lat_s, surf_sub, cmap="Spectral_r",
                                shading="auto", vmin=40, vmax=300,
                                transform=ccrs.PlateCarree())
            gl = ax1.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
            gl.top_labels = False; gl.right_labels = False
            gl.xlocator = mticker.FixedLocator([60, 80, 100, 120, 140])
            gl.ylocator = mticker.FixedLocator([0, 15, 30, 45, 60])
            plt.colorbar(im, ax=ax1, shrink=0.75, label="Surface CO (ppbv)")
            ax1.set_title("Surface CO — Oct 2022 Monthly Mean", fontsize=12, fontweight="bold")

    # Panel B: Profile comparison
    ax2 = fig.add_subplot(1, 2, 2)

    # L3 月均廓线
    if monthly_files:
        data_m = read_mop03(monthly_files[0])
        lat_i, lon_i, _, _ = asia_slice_l3(data_m)
        for field, label, ls, color in [
            ("co_day", "L3 Monthly (Oct 2022, Day)", "-", "#c0392b"),
            ("co_night", "L3 Monthly (Oct 2022, Night)", "--", "#8e44ad"),
        ]:
            co = data_m[field]
            if co is not None:
                sub = co[lat_i, :, :][:, lon_i, :]
                mean_3d = np.nanmean(sub, axis=(0, 1))
                ax2.plot(mean_3d, data_m["pressure"], ls, color=color,
                         linewidth=2.5, markersize=5, label=label)

    # L2 廓线 (Sep 平均, 日间)
    l2_day_profs = []
    for f in l2_files:
        if "202209" in f:
            try:
                d = read_mop02t(f)
                mask = asia_mask_l2(d)
                prof = d["co_profile"][mask, :, 0]  # daytime
                if prof.shape[0] > 100:
                    l2_day_profs.append(np.nanmean(prof, axis=0))
            except:
                pass
    if l2_day_profs:
        l2_mean = np.nanmean(np.array(l2_day_profs), axis=0)
        l2_std = np.nanstd(np.array(l2_day_profs), axis=0)
        ax2.plot(l2_mean, PRESSURE_L2_PROF, "o-", color="#2980b9",
                 linewidth=2.5, markersize=6, label="L2 TIR mean (Sep 2022, Day)")
        ax2.fill_betweenx(PRESSURE_L2_PROF, l2_mean - l2_std, l2_mean + l2_std,
                          color="#2980b9", alpha=0.15)

    ax2.set_ylim(100, 950)
    ax2.invert_yaxis()
    ax2.set_xlabel("CO Mixing Ratio (ppbv)", fontsize=11)
    ax2.set_ylabel("Pressure (hPa)", fontsize=11)
    ax2.set_title("CO Vertical Profile Comparison", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig_summary_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  保存: fig_summary_comparison.png")


if __name__ == "__main__":
    main()
