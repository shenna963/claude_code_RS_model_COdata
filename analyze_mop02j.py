#!/usr/bin/env python3
"""
MOP02J (TIR+NIR 联合反演) CO 数据分析
- 垂直廓线 (日/夜)
- 柱总量空间分布散点
- 与 MOP02T 对比 (如有对应数据)
"""

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os, glob

DATA_DIR = r"c:\Users\shenn\Desktop\AI大模型\mopitt_data"
OUTPUT_DIR = r"c:\Users\shenn\Desktop\AI大模型\mopitt_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LON_MIN, LON_MAX = 60, 150
LAT_MIN, LAT_MAX = 0, 60
PRESSURE = [900, 800, 700, 600, 500, 400, 300, 200, 100]


def _read_l2(filepath):
    """通用 L2 读取 (MOP02T / MOP02J 共用)"""
    with h5py.File(filepath, "r") as f:
        df = "/HDFEOS/SWATHS/MOP02/Data Fields/"
        gf = "/HDFEOS/SWATHS/MOP02/Geolocation Fields/"
        co_profile = f[df + "RetrievedCOMixingRatioProfile"][:]   # (nTim, 9, 2)
        co_column  = f[df + "RetrievedCOTotalColumn"][:]           # (nTim, 2)
        co_surface = f[df + "RetrievedCOSurfaceMixingRatio"][:]    # (nTim, 2)
        apriori    = f[df + "APrioriCOMixingRatioProfile"][:]
        try:
            dofs = f[df + "DegreesofFreedomforSignal"][:]
        except KeyError:
            dofs = None
        lat = f[gf + "Latitude"][:]
        lon = f[gf + "Longitude"][:]

    valid = co_profile[:, 0, 0] > 0

    def _c(arr):
        out = arr.copy().astype(float)
        if out.ndim >= 2:
            out[~valid, :] = np.nan
        else:
            out[~valid] = np.nan
        return out

    return {
        "co_profile": _c(co_profile),
        "co_column": _c(co_column),
        "co_surface": _c(co_surface),
        "apriori": apriori,
        "dofs": _c(dofs) if dofs is not None else None,
        "lat": _c(lat),
        "lon": _c(lon),
        "n_valid": valid.sum(),
        "filename": os.path.basename(filepath),
    }

read_mop02j = _read_l2
read_mop02t = _read_l2


def asia_mask(data):
    return ((data["lat"] >= LAT_MIN) & (data["lat"] <= LAT_MAX) &
            (data["lon"] >= LON_MIN) & (data["lon"] <= LON_MAX) &
            ~np.isnan(data["lat"]))


# ========== 读取所有 MOP02J ==========
j2_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*MOP02J*.he5"), recursive=True))
print(f"MOP02J files: {len(j2_files)}")

groups = {"Sep": [], "Oct": [], "Nov": []}
for f in j2_files:
    try:
        d = read_mop02j(f)
        date = d["filename"][7:11]
        if "202209" in f: groups["Sep"].append(d)
        elif "202210" in f: groups["Oct"].append(d)
        else: groups["Nov"].append(d)
        print(f"  {d['filename']}: {d['n_valid']} valid")
    except Exception as e:
        print(f"  FAIL {f}: {e}")

# ========== 1. 垂直廓线 (日/夜) ==========
print("\n=== 1. Vertical Profiles ===")

for grp_name, datasets in groups.items():
    if not datasets:
        continue
    for ch, ch_label in [("day", "Daytime"), ("night", "Nighttime")]:
        ch_idx = 0 if ch == "day" else 1
        fig, ax = plt.subplots(figsize=(7, 8))
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(datasets), 3)))

        for i, data in enumerate(datasets):
            mask = asia_mask(data)
            prof = data["co_profile"][mask, :, ch_idx]
            n = prof.shape[0]
            if n < 10:
                continue
            mean_p = np.nanmean(prof, axis=0)
            std_p = np.nanstd(prof, axis=0)
            date_str = data["filename"][7:17]
            ax.plot(mean_p, PRESSURE, "s-", color=colors[i], linewidth=2,
                    markersize=4, label=f"{date_str} (N={n})")
            ax.fill_betweenx(PRESSURE, mean_p - std_p, mean_p + std_p,
                             color=colors[i], alpha=0.12)

        ax.set_ylim(100, 950); ax.invert_yaxis()
        ax.set_xlabel("CO Mixing Ratio (ppbv)", fontsize=12)
        ax.set_ylabel("Pressure (hPa)", fontsize=12)
        ax.set_title(f"MOP02J (TIR+NIR) CO Vertical Profile\n{grp_name} 2022, {ch_label}, Asia", fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out = os.path.join(OUTPUT_DIR, f"fig_mop02j_profile_{grp_name}_{ch}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  {out}")

# ========== 2. 柱总量散点 ==========
print("\n=== 2. Column Scatter ===")

for grp_name, datasets in groups.items():
    if not datasets:
        continue
    for ch, ch_label in [("day", "Daytime"), ("night", "Nighttime")]:
        ch_idx = 0 if ch == "day" else 1
        fig = plt.figure(figsize=(12, 7))
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX])
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, linestyle="--", alpha=0.4)
        ax.add_feature(cfeature.OCEAN, facecolor="#eef2f6", alpha=0.3)

        lons_all, lats_all, cols_all = [], [], []
        for data in datasets:
            mask = asia_mask(data)
            n = mask.sum()
            if n > 15000:
                rng = np.random.default_rng(42)
                idx = rng.choice(np.where(mask)[0], 15000, replace=False)
                mask = np.zeros_like(mask, dtype=bool)
                mask[idx] = True
            lons_all.append(data["lon"][mask])
            lats_all.append(data["lat"][mask])
            cols_all.append(data["co_column"][mask, ch_idx])

        if lons_all:
            lo = np.concatenate(lons_all)
            la = np.concatenate(lats_all)
            co = np.concatenate(cols_all)
            sc = ax.scatter(lo, la, c=co * 1e-18, s=2, alpha=0.5,
                            cmap="Spectral_r", vmin=1.0, vmax=3.5,
                            transform=ccrs.PlateCarree())
            cbar = plt.colorbar(sc, ax=ax, shrink=0.75, pad=0.04)
            cbar.set_label("CO Total Column (x10^18 molec/cm2)", fontsize=11)

        gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
        gl.top_labels = False; gl.right_labels = False
        gl.xlocator = mticker.FixedLocator([60, 80, 100, 120, 140])
        gl.ylocator = mticker.FixedLocator([0, 15, 30, 45, 60])
        ax.set_title(f"MOP02J (TIR+NIR) CO Total Column\n{grp_name} 2022, {ch_label}, Asia", fontsize=13, fontweight="bold")
        plt.tight_layout()
        out = os.path.join(OUTPUT_DIR, f"fig_mop02j_column_{grp_name}_{ch}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  {out}")

# ========== 3. MOP02J vs MOP02T 对比 ==========
print("\n=== 3. 2J vs 2T Comparison ===")

# 找同时有2J和2T的日期
t2_files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*MOP02T*.he5"), recursive=True))
shared_dates = []
for jf in j2_files:
    j_date = os.path.basename(jf)[7:15]
    for tf in t2_files:
        if j_date in tf:
            shared_dates.append((jf, tf, j_date))
            break

print(f"  Shared dates: {len(shared_dates)}")

for jf, tf, date_str in shared_dates:
    dj = read_mop02j(jf)
    dt = read_mop02t(tf)

    for ch, ch_label in [("day", "Daytime"), ("night", "Nighttime")]:
        ch_idx = 0 if ch == "day" else 1
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        for ax, data, label, color in [
            (ax1, dj, "MOP02J (TIR+NIR)", "#c0392b"),
            (ax2, dt, "MOP02T (TIR only)", "#2980b9"),
        ]:
            mask = asia_mask(data)
            prof = data["co_profile"][mask, :, ch_idx]
            if prof.shape[0] < 10:
                continue
            mean_p = np.nanmean(prof, axis=0)
            std_p = np.nanstd(prof, axis=0)
            ax.plot(mean_p, PRESSURE, "s-", color=color, linewidth=2.5, markersize=5)
            ax.fill_betweenx(PRESSURE, mean_p - std_p, mean_p + std_p,
                             color=color, alpha=0.15)
            ax.set_ylim(100, 950); ax.invert_yaxis()
            ax.set_xlabel("CO (ppbv)")
            ax.set_ylabel("Pressure (hPa)")
            ax.set_title(f"{label}\n{date_str} (N={prof.shape[0]})", fontsize=11, fontweight="bold")
            ax.grid(True, alpha=0.3)

        fig.suptitle(f"MOP02J vs MOP02T — {date_str}, {ch_label}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        out = os.path.join(OUTPUT_DIR, f"fig_compare_2Jvs2T_{date_str}_{ch}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  {out}")

# ========== 4. 综合对比 ==========
print("\n=== 4. Summary ===")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for idx, (grp_name, datasets) in enumerate(groups.items()):
    ax = axes[idx]
    if not datasets:
        continue
    j2_means = []
    t2_means = []
    for data in datasets:
        mask = asia_mask(data)
        prof = data["co_profile"][mask, :, 0]  # day
        if prof.shape[0] > 10:
            j2_means.append(np.nanmean(prof, axis=0))

    # 对应MOP02T
    for data in datasets:
        date_str = data["filename"][7:17]
        for tf in t2_files:
            if date_str in tf:
                try:
                    dt2 = read_mop02t(tf)
                    mask = asia_mask(dt2)
                    prof = dt2["co_profile"][mask, :, 0]
                    if prof.shape[0] > 10:
                        t2_means.append(np.nanmean(prof, axis=0))
                except:
                    pass
                break

    if j2_means:
        j2_mean = np.nanmean(j2_means, axis=0)
        j2_std = np.nanstd(j2_means, axis=0)
        ax.plot(j2_mean, PRESSURE, "s-", color="#c0392b", linewidth=2.5,
                markersize=5, label="MOP02J (TIR+NIR)")
        ax.fill_betweenx(PRESSURE, j2_mean - j2_std, j2_mean + j2_std,
                         color="#c0392b", alpha=0.12)

    if t2_means:
        t2_mean = np.nanmean(t2_means, axis=0)
        t2_std = np.nanstd(t2_means, axis=0)
        ax.plot(t2_mean, PRESSURE, "o--", color="#2980b9", linewidth=2.5,
                markersize=5, label="MOP02T (TIR only)")
        ax.fill_betweenx(PRESSURE, t2_mean - t2_std, t2_mean + t2_std,
                         color="#2980b9", alpha=0.10)

    ax.set_ylim(100, 950); ax.invert_yaxis()
    ax.set_xlabel("CO (ppbv)")
    ax.set_ylabel("Pressure (hPa)")
    ax.set_title(f"{grp_name} 2022 (Daytime)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

fig.suptitle("MOP02J vs MOP02T CO Vertical Profile Comparison — Asia", fontsize=14, fontweight="bold")
plt.tight_layout()
out = os.path.join(OUTPUT_DIR, "fig_mop02j_summary_2Jvs2T.png")
fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"  {out}")

print(f"\nDone! Figures in: {OUTPUT_DIR}")
