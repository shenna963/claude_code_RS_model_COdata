"""
ECMWF Reanalysis CO Analysis — Oct 12-13, 2022
3 files: model levels (60L), pressure levels (25L), surface (tcco)
"""
import h5py, numpy as np, os, datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mticker
import cartopy.crs as ccrs, cartopy.feature as cfeature

DATA = r'd:\AI大模型\ECMWF'
OUT = r'd:\AI大模型\ECMWF\figures'
os.makedirs(OUT, exist_ok=True)

ASIA_LON = (60, 150)
ASIA_LAT = (0, 60)

CO_MOLAR = 28.01e-3
NA = 6.02214076e23
TCCO_CONV = (1.0 / CO_MOLAR) * NA / 10000  # kg/m2 -> molec/cm2
MMR_TO_PPB = (28.97 / 28.01) * 1e9  # kg/kg -> ppb (M_air/M_co * 1e9)


def plot_column_grid(lons2d, lats2d, col_grid, title, outpath):
    vmax = np.nanpercentile(col_grid, 98)
    vmin = max(np.nanpercentile(col_grid, 2), 0.5e18)

    fig = plt.figure(figsize=(12, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([ASIA_LON[0], ASIA_LON[1], ASIA_LAT[0], ASIA_LAT[1]])
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle='--', alpha=0.4)
    ax.add_feature(cfeature.OCEAN, facecolor='#eef2f6', alpha=0.3)

    im = ax.pcolormesh(lons2d, lats2d, col_grid, cmap='Spectral_r',
                       vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree())
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
    gl.top_labels = False; gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([60, 80, 100, 120, 140])
    gl.ylocator = mticker.FixedLocator([0, 15, 30, 45, 60])
    cbar = plt.colorbar(im, ax=ax, shrink=0.75, pad=0.04)
    cbar.set_label('CO Total Column (molec/cm$^2$)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {os.path.basename(outpath)}')


def plot_profile_grid(mean_co, plev_hpa, title, outpath):
    """Vertical profile: mean_co in ppb, plev_hpa in hPa."""
    # Sort by pressure descending (high pressure at bottom)
    idx = np.argsort(plev_hpa)[::-1]
    p_sorted = plev_hpa[idx]
    co_sorted = mean_co[idx]

    fig, ax = plt.subplots(1, 1, figsize=(6, 8))
    ax.plot(co_sorted, p_sorted, 'b-', linewidth=2)
    ax.set_xlabel('CO (ppb)', fontsize=11)
    ax.set_ylabel('Pressure (hPa)', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_yscale('log')
    ax.set_ylim(1000, 1)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {os.path.basename(outpath)}')


print('=== ECMWF ===')

# === Load data ===
with h5py.File(os.path.join(DATA, 'data_sfc.nc'), 'r') as h:
    tcco = h['tcco'][:].astype(np.float64)
    vt = h['valid_time'][:]
    lat_sfc = h['latitude'][:]
    lon_sfc = h['longitude'][:]

with h5py.File(os.path.join(DATA, 'data_plev.nc'), 'r') as h:
    co_plev = h['co'][:].astype(np.float64)  # (16, 25, 241, 480) kg/kg
    plev_hpa = h['pressure_level'][:]  # already in hPa

lons2d, lats2d = np.meshgrid(lon_sfc, lat_sfc)
asia_lat_idx = (lat_sfc >= ASIA_LAT[0]) & (lat_sfc <= ASIA_LAT[1])
asia_lon_idx = (lon_sfc >= ASIA_LON[0]) & (lon_sfc <= ASIA_LON[1])

# Group time indices by date
dates = [datetime.datetime.utcfromtimestamp(t) for t in vt]
by_date = {}
for i, d in enumerate(dates):
    key = d.strftime('%Y-%m-%d')
    by_date.setdefault(key, []).append(i)

print(f'  Time steps: {len(vt)}, dates: {sorted(by_date.keys())}')

for date_str in sorted(by_date.keys()):
    idxs = by_date[date_str]
    date_tag = date_str.replace('-', '')
    print(f'\n  {date_str}: {len(idxs)} time steps ({dates[idxs[0]].strftime("%HZ")}-{dates[idxs[-1]].strftime("%HZ")})')

    # === Column figure ===
    tcco_day = tcco[idxs][:, asia_lat_idx, :][:, :, asia_lon_idx] * TCCO_CONV
    mean_col = np.nanmean(tcco_day, axis=0)
    lon_as = lons2d[asia_lat_idx, :][:, asia_lon_idx]
    lat_as = lats2d[asia_lat_idx, :][:, asia_lon_idx]
    n_valid = np.isfinite(mean_col).sum()
    print(f'    Column: {n_valid:,} valid, mean={np.nanmean(mean_col)/1e18:.2f} x1e18')

    plot_column_grid(lon_as, lat_as, mean_col,
                     f'ECMWF CO Total Column — {date_str} Mean',
                     os.path.join(OUT, f'fig_ecmwf_column_{date_tag}.png'))

    # === Profile figure ===
    co_day = co_plev[idxs][:, :, asia_lat_idx, :][:, :, :, asia_lon_idx]  # (nT, 25, nLat, nLon)
    co_mean = np.nanmean(co_day, axis=(0, 2, 3)) * MMR_TO_PPB  # (25,) in ppb
    print(f'    Profile CO range: {co_mean.min():.0f} - {co_mean.max():.0f} ppb')

    plot_profile_grid(co_mean, plev_hpa,
                      f'ECMWF Mean CO Profile over Asia — {date_str}',
                      os.path.join(OUT, f'fig_ecmwf_profile_{date_tag}.png'))

print('\nECMWF done.')
