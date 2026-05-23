"""
MERRA2 Reanalysis CO Analysis — Oct 12-13, 2022
2D chemistry: COCL (CO Column Burden), hourly
"""
import h5py, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mticker
import cartopy.crs as ccrs, cartopy.feature as cfeature

DATA = r'd:\AI大模型\MERRA2'
OUT = r'd:\AI大模型\MERRA2\figures'
os.makedirs(OUT, exist_ok=True)

ASIA_LON = (60, 150)
ASIA_LAT = (0, 60)
CO_MOLAR = 28.01e-3
NA = 6.02214076e23
COCL_CONV = (1.0 / CO_MOLAR) * NA / 10000  # kg/m2 -> molec/cm2

def plot_column_grid(lons2d, lats2d, col_grid, title, outpath):
    vmax = np.nanpercentile(col_grid, 98)
    vmin = max(np.nanpercentile(col_grid, 2), 1.0e18)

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
    cbar.set_label('CO Column Burden (molec/cm$^2$)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)

print('=== MERRA2 ===')
files = sorted([f for f in os.listdir(DATA) if f.endswith('.nc4')])

for fn in files:
    date = fn.split('.')[2][:8]  # 20221012
    date_str = f'{date[:4]}-{date[4:6]}-{date[6:8]}'
    fp = os.path.join(DATA, fn)
    with h5py.File(fp, 'r') as h:
        cocl = h['COCL'][:].astype(np.float64)  # (24, 361, 576)
        lat = h['lat'][:]
        lon = h['lon'][:]

    # Mask fill (1e15)
    cocl[cocl > 1e14] = np.nan
    cocl *= COCL_CONV

    lons2d, lats2d = np.meshgrid(lon, lat)
    asia_lat = (lat >= ASIA_LAT[0]) & (lat <= ASIA_LAT[1])
    asia_lon = (lon >= ASIA_LON[0]) & (lon <= ASIA_LON[1])

    cocl_asia = cocl[:, asia_lat, :][:, :, asia_lon]
    lon_as = lons2d[asia_lat, :][:, asia_lon]
    lat_as = lats2d[asia_lat, :][:, asia_lon]

    # Daily mean
    mean_col = np.nanmean(cocl_asia, axis=0)
    n_pixels = (~np.isnan(cocl_asia)).sum()
    n_hours = cocl_asia.shape[0]
    print(f'  {date_str}: {n_hours}h, {n_pixels:,} valid points, mean={np.nanmean(mean_col)/1e18:.2f} x1e18')

    plot_column_grid(lon_as, lat_as, mean_col,
                     f'MERRA2 CO Column Burden — {date_str} Daily Mean',
                     os.path.join(OUT, f'fig_merra2_column_{date}.png'))

print('MERRA2 done.')
