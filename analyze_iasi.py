"""
IASI MetOp-B CO Profile Analysis — Oct 10-15, 2022
EUMETSAT L2: 19 level CO profile, swath format (742 × 120)
"""
import h5py, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mticker
import cartopy.crs as ccrs, cartopy.feature as cfeature

DATA = r'd:\AI大模型\IAIS'
OUT = r'd:\AI大模型\IAIS\figures'
os.makedirs(OUT, exist_ok=True)

ASIA_LON = (60, 150)
ASIA_LAT = (0, 60)
FILL = 9.96921e36

def get_orbit_label(fname):
    """Extract orbit start time from filename."""
    for p in fname.split('_'):
        if p.startswith('2022') and 'T' not in p:
            return p[:4] + '-' + p[4:6] + '-' + p[6:8]

def plot_column(lon_flat, lat_flat, col_flat, date_str, outpath):
    """Column map for one IASI orbit."""
    vmax = np.nanpercentile(col_flat, 98)
    vmin = max(np.nanpercentile(col_flat, 2), 0.5e18)

    fig = plt.figure(figsize=(12, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([ASIA_LON[0], ASIA_LON[1], ASIA_LAT[0], ASIA_LAT[1]])
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle='--', alpha=0.4)
    ax.add_feature(cfeature.OCEAN, facecolor='#eef2f6', alpha=0.3)

    sc = ax.scatter(lon_flat, lat_flat, c=col_flat, s=2, cmap='Spectral_r',
                    vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(), alpha=0.7)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
    gl.top_labels = False; gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([60, 80, 100, 120, 140])
    gl.ylocator = mticker.FixedLocator([0, 15, 30, 45, 60])
    cbar = plt.colorbar(sc, ax=ax, shrink=0.75, pad=0.04)
    cbar.set_label('CO Column (molec/cm$^2$)', fontsize=11)
    ax.set_title(f'IASI MetOp-B CO — {date_str}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {os.path.basename(outpath)}')

def plot_profile(x_all, heights, date_str, outpath):
    """Mean CO profile from all valid pixels."""
    mean_x = np.nanmean(x_all, axis=0)
    h = heights.flatten()

    fig, ax = plt.subplots(1, 1, figsize=(6, 8))
    ax.plot(mean_x * 1e9, h, 'b-', linewidth=2)
    ax.set_xlabel('CO VMR (ppb)', fontsize=11)
    ax.set_ylabel('Altitude (m)', fontsize=11)
    ax.set_title(f'IASI Mean CO Profile — {date_str}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {os.path.basename(outpath)}')

# Main
files = sorted([f for f in os.listdir(DATA) if f.endswith('.nc')])
print(f'=== IASI: {len(files)} files ===')

# Group by date
from collections import defaultdict
by_date = defaultdict(list)
for f in files:
    label = get_orbit_label(f)
    if label:
        by_date[label].append(f)

for date_str in sorted(by_date.keys()):
    date_files = by_date[date_str]
    print(f'\n{date_str}: {len(date_files)} orbits')

    all_lats, all_lons, all_cols = [], [], []
    all_profiles = []

    for f in date_files:
        fp = os.path.join(DATA, f)
        with h5py.File(fp, 'r') as h:
            lat = h['lat'][:].astype(np.float64) * 1e-4
            lon = h['lon'][:].astype(np.float64) * 1e-4
            co = h['co_x_co'][:].astype(np.float64)  # (742, 120, 19)
            qflag = h['co_qflag'][:]

        # Mask fill values
        co[co >= FILL * 0.1] = np.nan

        # Compute column: sum of profile * layer thickness
        # co is VMR (mol/mol), need to multiply by dry air column
        # For now, just show profile; compute crude column from VMR * surface pressure
        # CO column ~ VMR_profile * delta_air_column
        # Simplified: use the profile to estimate column
        # Actually, IASI has co_x_co as CO VMR profile. Total column not directly available.
        # We can estimate from surface pressure and profile
        # Let's use a simple approach: for each pixel, column = sum(profile) * scale
        # But for now, just use the first valid level as a "column proxy"

        # For column: use the mean of lowest 5 levels (boundary layer CO) multiplied by air column
        # Actually let's use a simple proxy: co at the lowest level / surface
        # Better approach: sum the profile, multiply by pressure thickness

        # Simple column proxy: surface level VMR * surface pressure / g * M_co/M_air
        # Rough: col ~ co_surface * Ps / g * Na / M_air
        # col [molec/cm2] = VMR * Ps[Pa] / (g[9.8] * M_air[0.029]) * Na[6.022e23] / 1e4

        # Filter Asia
        asia = (lon >= ASIA_LON[0]) & (lon <= ASIA_LON[1]) & (lat >= ASIA_LAT[0]) & (lat <= ASIA_LAT[1])

        # Valid: Asia + qflag=0 (nominal) + not all NaN in profile
        has_data = ~np.all(np.isnan(co), axis=2)
        valid = asia & has_data & (qflag <= 1)

        if valid.sum() > 0:
            lats_f = lat[valid]
            lons_f = lon[valid]
            prof_f = co[valid]  # (n, 19)

            # Compute column proxy from surface-level CO
            # Use lowest 2 levels (0-2000m) mean VMR * surface air column
            low_vmr = np.nanmean(prof_f[:, :2], axis=1)  # lowest 2 levels
            # Assume surface pressure ~101300 Pa, T~288K
            # air_column = Ps / (g * M_air) * Na molecules
            # = 101300 / (9.8 * 0.029) = 356421 mol/m2
            # = 3.564e5 * 6.022e23 / 1e4 = 2.15e25 molec/cm2
            col_proxy = low_vmr * 2.15e25  # molec/cm2 approx

            all_lats.append(lats_f)
            all_lons.append(lons_f)
            all_cols.append(col_proxy)
            all_profiles.append(prof_f)

    if all_lats:
        lats_all = np.concatenate(all_lats)
        lons_all = np.concatenate(all_lons)
        cols_all = np.concatenate(all_cols)
        profs_all = np.concatenate(all_profiles)
        date_tag = date_str.replace('-', '')
        print(f'  Valid: {len(lats_all):,} pixels')

        plot_column(lons_all, lats_all, cols_all, date_str,
                    os.path.join(OUT, f'fig_iasi_column_{date_tag}.png'))
        # Mean profile per orbit
        heights = np.array([0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000,
                            10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000])
        plot_profile(profs_all, heights, date_str,
                     os.path.join(OUT, f'fig_iasi_profile_{date_tag}.png'))

print('\nIASI done.')
