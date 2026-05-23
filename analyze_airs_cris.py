"""
AIRS & CrIS TROPESS L2 CO Analysis — Oct 12-13, 2022
Both share identical structure: 14-level CO profile + total column
Units: col [mol/m2] -> molec/cm2; x/VMR [mol/mol]; p [hPa]
"""
import h5py, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mticker
import cartopy.crs as ccrs, cartopy.feature as cfeature

ASIA_LON = (60, 150)
ASIA_LAT = (0, 60)
COL_CONV = 6.022141e19  # mol/m2 -> molec/cm2
FILL = -999.0

def load_tropess_files(datadir, file_prefix):
    """Load all TROPESS L2 files for given instrument."""
    files = sorted([f for f in os.listdir(datadir) if f.endswith('.nc') and file_prefix in f])
    results = {}
    for f in files:
        # Extract date from filename (look for 2022XXXX)
        for part in f.split('_'):
            if part.startswith('2022') and len(part) == 8:
                date = part
                break
        else:
            continue
        fp = os.path.join(datadir, f)
        with h5py.File(fp, 'r') as h:
            lat = h['latitude'][:].astype(np.float64)
            lon = h['longitude'][:].astype(np.float64)
            col_raw = h['col'][:].astype(np.float64)
            x_raw = h['x'][:].astype(np.float64)   # (n, 14) VMR
            xa_raw = h['xa'][:].astype(np.float64)
            ak = h['ak_col'][:].astype(np.float64)
            p_raw = h['pressure'][:].astype(np.float64)

        # Mask fill values
        col = np.where(col_raw > FILL * 0.5, col_raw * COL_CONV, np.nan)
        x = np.where(x_raw > FILL * 0.5, x_raw, np.nan)
        xa = np.where(xa_raw > FILL * 0.5, xa_raw, np.nan)
        p = np.where(p_raw > FILL * 0.5, p_raw, np.nan)

        # Filter Asia
        asia = (lon >= ASIA_LON[0]) & (lon <= ASIA_LON[1]) & (lat >= ASIA_LAT[0]) & (lat <= ASIA_LAT[1])
        valid = asia & (~np.isnan(col)) & (col > 0)

        if valid.sum() > 0:
            results[date] = {
                'lat': lat[valid], 'lon': lon[valid], 'col': col[valid],
                'x': x[valid], 'xa': xa[valid], 'ak': ak[valid], 'p': p[valid],
                'n': valid.sum()
            }
    return results

def plot_column(lon, lat, col, title, outpath):
    vmax = np.nanpercentile(col, 98)
    vmin = max(np.nanpercentile(col, 2), 0.5e18)

    fig = plt.figure(figsize=(12, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([ASIA_LON[0], ASIA_LON[1], ASIA_LAT[0], ASIA_LAT[1]])
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle='--', alpha=0.4)
    ax.add_feature(cfeature.OCEAN, facecolor='#eef2f6', alpha=0.3)

    sc = ax.scatter(lon, lat, c=col, s=2, cmap='Spectral_r', vmin=vmin, vmax=vmax,
                    transform=ccrs.PlateCarree(), alpha=0.7)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
    gl.top_labels = False; gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([60, 80, 100, 120, 140])
    gl.ylocator = mticker.FixedLocator([0, 15, 30, 45, 60])
    cbar = plt.colorbar(sc, ax=ax, shrink=0.75, pad=0.04)
    cbar.set_label('CO Total Column (molec/cm$^2$)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {os.path.basename(outpath)}')

def plot_profile(x, xa, ak, p, title, outpath):
    # Mean profiles, per-level (ignore NaN)
    mean_p = np.nanmean(p, axis=0)  # already hPa
    mean_x = np.nanmean(x, axis=0) * 1e9  # -> ppb
    mean_xa = np.nanmean(xa, axis=0) * 1e9
    mean_ak = np.nanmean(ak, axis=0)

    # Remove levels where all pressure is NaN
    valid_lev = ~np.isnan(mean_p)
    mean_p = mean_p[valid_lev]
    mean_x = mean_x[valid_lev]
    mean_xa = mean_xa[valid_lev]
    mean_ak = mean_ak[valid_lev]

    # Sort by pressure descending (surface first)
    idx = np.argsort(mean_p)[::-1]
    mean_p = mean_p[idx]
    mean_x = mean_x[idx]
    mean_xa = mean_xa[idx]
    mean_ak = mean_ak[idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8), sharey=True)

    ax1.plot(mean_x, mean_p, 'b-', linewidth=2, label='Retrieved')
    ax1.plot(mean_xa, mean_p, 'r--', linewidth=1.5, label='A Priori')
    ax1.set_xlabel('CO VMR (ppb)', fontsize=11)
    ax1.set_ylabel('Pressure (hPa)', fontsize=11)
    ax1.set_title('Mean CO Profile', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.set_yscale('log')
    ax1.set_ylim(1000, 100)
    ax1.invert_yaxis()
    ax1.grid(True, alpha=0.3)

    ax2.plot(mean_ak, mean_p, 'r-', linewidth=2)
    ax2.set_xlabel('Column Averaging Kernel', fontsize=11)
    ax2.set_title('Mean Column Averaging Kernel', fontsize=12, fontweight='bold')
    ax2.axvline(x=0, color='gray', linestyle='--', linewidth=0.5)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {os.path.basename(outpath)}')

# ========== AIRS ==========
print('=== AIRS-Aqua ===')
airs_data = load_tropess_files(r'd:\AI大模型\AIRS', 'AIRS-Aqua')
for date, d in airs_data.items():
    date_str = f'{date[:4]}-{date[4:6]}-{date[6:8]}'
    n = d['n']
    print(f'  {date_str}: {n:,} valid pixels')
    outdir = r'd:\AI大模型\AIRS\figures'
    os.makedirs(outdir, exist_ok=True)
    plot_column(d['lon'], d['lat'], d['col'],
                f'AIRS-Aqua CO Total Column — {date_str}',
                os.path.join(outdir, f'fig_airs_column_{date}.png'))
    plot_profile(d['x'], d['xa'], d['ak'], d['p'],
                 f'AIRS-Aqua CO Profile — {date_str}',
                 os.path.join(outdir, f'fig_airs_profile_{date}.png'))

# ========== CrIS ==========
print('\n=== CrIS-JPSS1 ===')
cris_data = load_tropess_files(r'd:\AI大模型\CrIS', 'CrIS-JPSS1')
for date, d in cris_data.items():
    date_str = f'{date[:4]}-{date[4:6]}-{date[6:8]}'
    n = d['n']
    print(f'  {date_str}: {n:,} valid pixels')
    outdir = r'd:\AI大模型\CrIS\figures'
    os.makedirs(outdir, exist_ok=True)
    plot_column(d['lon'], d['lat'], d['col'],
                f'CrIS-JPSS1 CO Total Column — {date_str}',
                os.path.join(outdir, f'fig_cris_column_{date}.png'))
    plot_profile(d['x'], d['xa'], d['ak'], d['p'],
                 f'CrIS-JPSS1 CO Profile — {date_str}',
                 os.path.join(outdir, f'fig_cris_profile_{date}.png'))

print('\nAIRS + CrIS done.')
