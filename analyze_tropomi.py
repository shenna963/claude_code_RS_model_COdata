"""
TROPOMI Sentinel-5P CO Analysis — Oct 12 & 13, 2022
Produces: CO total column maps + a priori profile / averaging kernel plots
"""
import h5py, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mticker
import cartopy.crs as ccrs, cartopy.feature as cfeature

DATA = r'd:\AI大模型\Tropomi'
OUT  = r'd:\AI大模型\Tropomi\figures'
os.makedirs(OUT, exist_ok=True)

CONV = 6.022141e19  # mol/m2 -> molec/cm2
LON_RANGE = (60, 150)
LAT_RANGE = (0, 60)

def load_day_files(day_str):
    """Load all OFFL files for a given date, concatenate and filter Asia region."""
    target = f'202210{day_str}'
    all_nc = [f for f in os.listdir(DATA) if f.endswith('.nc')]
    # Filter by orbit start date (first timestamp after CO_____), not processing date
    def orbit_date(fname):
        for part in fname.split('_'):
            if part.startswith('2022') and 'T' in part:
                return part.split('T')[0]
        return ''
    # Prefer OFFL over NRTI
    files = sorted([f for f in all_nc if 'OFFL' in f and orbit_date(f) == target])
    if not files:
        files = sorted([f for f in all_nc if 'NRTI' in f and orbit_date(f) == target])
    files = [os.path.join(DATA, f) for f in files]
    print(f'2022-10-{day_str}: {len(files)} files')

    lats, lons, cos, qas, aps, aks, pls = [], [], [], [], [], [], []
    for f in files:
        with h5py.File(f, 'r') as h:
            fill = 9.96921e36
            lat = h['PRODUCT/latitude'][0]
            lon = h['PRODUCT/longitude'][0]
            co  = h['PRODUCT/carbonmonoxide_total_column'][0].astype(np.float64)
            qa  = h['PRODUCT/qa_value'][0].astype(float) / 100.0
            ap  = h['PRODUCT/SUPPORT_DATA/INPUT_DATA/carbonmonoxide_profile_apriori'][0].astype(np.float64)
            ak  = h['PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/column_averaging_kernel'][0]
            pl  = h['PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/pressure_levels'][0]

            # Mask fill then convert
            co[co >= fill * 0.1] = np.nan
            co *= CONV
            ap[np.abs(ap) >= fill * 0.1] = np.nan
            ap *= CONV
            # Filter Asia
            asia = (lon >= LON_RANGE[0]) & (lon <= LON_RANGE[1]) & (lat >= LAT_RANGE[0]) & (lat <= LAT_RANGE[1])
            # Combine with QA > 0.5
            valid = asia & (qa >= 0.5) & (~np.isnan(co))

            if valid.sum() > 0:
                lats.append(lat[valid])
                lons.append(lon[valid])
                cos.append(co[valid])
                qas.append(qa[valid])
                aps.append(ap[valid])
                aks.append(ak[valid])
                pls.append(pl[valid])

    if lats:
        return (np.concatenate(lats), np.concatenate(lons), np.concatenate(cos),
                np.concatenate(aps), np.concatenate(aks), np.concatenate(pls))
    return None, None, None, None, None, None

def plot_column(lon, lat, co, day_str, outpath):
    """Spatial map of CO total column."""
    fig = plt.figure(figsize=(12, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([LON_RANGE[0], LON_RANGE[1], LAT_RANGE[0], LAT_RANGE[1]])
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle='--', alpha=0.4)
    ax.add_feature(cfeature.OCEAN, facecolor='#eef2f6', alpha=0.3)

    # Scatter plot for swath data
    sc = ax.scatter(lon, lat, c=co, s=1.5, cmap='Spectral_r', vmin=1.0e18, vmax=3.5e18,
                    transform=ccrs.PlateCarree(), alpha=0.7)

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
    gl.top_labels = False; gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([60, 80, 100, 120, 140])
    gl.ylocator = mticker.FixedLocator([0, 15, 30, 45, 60])

    cbar = plt.colorbar(sc, ax=ax, shrink=0.75, pad=0.04)
    cbar.set_label('CO Total Column (molec/cm$^2$)', fontsize=11)
    ax.set_title(f'TROPOMI CO Total Column — 2022-10-{day_str}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {outpath}')

def plot_profile(ap, ak, pl, day_str, outpath):
    """Vertical info: a priori profile + averaging kernel vs pressure."""
    # Mean a priori profile and averaging kernel across valid pixels
    mean_ap = np.nanmean(ap, axis=0)
    mean_ak = np.nanmean(ak, axis=0)
    mean_pl = np.nanmean(pl, axis=0) / 100.0  # Pa -> hPa

    # Sort by pressure (descending, surface first)
    idx = np.argsort(mean_pl)[::-1]
    mean_pl_s = mean_pl[idx]
    mean_ap_s = mean_ap[idx]
    mean_ak_s = mean_ak[idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8), sharey=True)

    # Left: a priori CO profile
    ax1.plot(mean_ap_s, mean_pl_s, 'b-', linewidth=2)
    ax1.set_xlabel('CO A Priori (molec/cm$^3$)', fontsize=11)
    ax1.set_ylabel('Pressure (hPa)', fontsize=11)
    ax1.set_title(f'A Priori CO Profile — 2022-10-{day_str}\n(mean over Asia)', fontsize=12, fontweight='bold')
    ax1.set_yscale('log')
    ax1.set_ylim(1000, 100)
    ax1.invert_yaxis()
    ax1.grid(True, alpha=0.3)

    # Right: column averaging kernel
    ax2.plot(mean_ak_s, mean_pl_s, 'r-', linewidth=2)
    ax2.set_xlabel('Column Averaging Kernel', fontsize=11)
    ax2.set_title(f'Column Averaging Kernel — 2022-10-{day_str}\n(mean over Asia)', fontsize=12, fontweight='bold')
    ax2.axvline(x=0, color='gray', linestyle='--', linewidth=0.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {outpath}')

def plot_single_file(fpath, day_str, orbit_label):
    """Plot CO column for a single orbit file."""
    fill = 9.96921e36
    with h5py.File(fpath, 'r') as h:
        lat = h['PRODUCT/latitude'][0]
        lon = h['PRODUCT/longitude'][0]
        co  = h['PRODUCT/carbonmonoxide_total_column'][0].astype(np.float64)
        qa  = h['PRODUCT/qa_value'][0].astype(float) / 100.0

        co[co >= fill * 0.1] = np.nan
        co *= CONV

        asia = (lon >= LON_RANGE[0]) & (lon <= LON_RANGE[1]) & (lat >= LAT_RANGE[0]) & (lat <= LAT_RANGE[1])
        valid = asia & (qa >= 0.5) & (~np.isnan(co))

        if valid.sum() == 0:
            print(f'    No valid pixels')
            return

        fig = plt.figure(figsize=(12, 7))
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_extent([LON_RANGE[0], LON_RANGE[1], LAT_RANGE[0], LAT_RANGE[1]])
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle='--', alpha=0.4)
        ax.add_feature(cfeature.OCEAN, facecolor='#eef2f6', alpha=0.3)

        sc = ax.scatter(lon[valid], lat[valid], c=co[valid], s=3, cmap='Spectral_r',
                        vmin=1.0e18, vmax=3.5e18, transform=ccrs.PlateCarree(), alpha=0.8)

        gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
        gl.top_labels = False; gl.right_labels = False
        gl.xlocator = mticker.FixedLocator([60, 80, 100, 120, 140])
        gl.ylocator = mticker.FixedLocator([0, 15, 30, 45, 60])

        cbar = plt.colorbar(sc, ax=ax, shrink=0.75, pad=0.04)
        cbar.set_label('CO Total Column (molec/cm$^2$)', fontsize=11)
        ax.set_title(f'TROPOMI CO — 2022-10-{day_str}  Orbit {orbit_label}', fontsize=13, fontweight='bold')
        plt.tight_layout()

        outname = f'fig_tropomi_column_Oct{day_str}_orbit{orbit_label}.png'
        outpath = os.path.join(OUT, outname)
        fig.savefig(outpath, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f'    {valid.sum():,} px -> {outname}')

def main():
    for day in ['12', '13']:
        target = f'202210{day}'
        all_nc = [f for f in os.listdir(DATA) if f.endswith('.nc')]
        def orbit_date(fname):
            for part in fname.split('_'):
                if part.startswith('2022') and 'T' in part:
                    return part.split('T')[0]
            return ''
        offl_files = sorted([os.path.join(DATA, f) for f in all_nc
                            if 'OFFL' in f and orbit_date(f) == target])

        print(f'\n=== Oct {day}: {len(offl_files)} orbits ===')

        # Per-orbit maps
        for i, fpath in enumerate(offl_files):
            orbit_label = chr(65 + i)  # A, B, C
            print(f'  Orbit {orbit_label}: {os.path.basename(fpath)[:55]}')
            plot_single_file(fpath, day, orbit_label)

        # Combined day map + profile
        lat, lon, co, ap, ak, pl = load_day_files(day)
        if lat is not None:
            print(f'  Combined: {len(lat):,} pixels')
            plot_column(lon, lat, co, day,
                        os.path.join(OUT, f'fig_tropomi_column_Oct{day}_combined.png'))
            plot_profile(ap, ak, pl, day,
                         os.path.join(OUT, f'fig_tropomi_profile_Oct{day}.png'))

    print('\nDone.')

if __name__ == '__main__':
    main()
