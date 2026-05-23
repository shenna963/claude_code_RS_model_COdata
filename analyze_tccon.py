"""
TCCON Hefei Ground-Based CO Analysis — Oct 12-13, 2022
Single station (31.9N, 117.17E): xco total column + prior_co profile
"""
import h5py, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = r'd:\AI大模型\TCCON'
OUT = r'd:\AI大模型\TCCON\figures'
os.makedirs(OUT, exist_ok=True)

print('=== TCCON Hefei ===')
fp = os.path.join(DATA, 'hf20151102_20231225.public.qc.nc')

with h5py.File(fp, 'r') as h:
    year = h['year'][:]
    day = h['day'][:]
    hour = h['hour'][:]
    xco = h['xco'][:].astype(np.float64)
    xco_err = h['xco_error'][:].astype(np.float64)
    prior_co = h['prior_co'][:]  # a priori profile (51 levels)
    ak_pressure = h['ak_pressure'][:]  # (51,) — same for all measurements

# Oct 12 = DOY 285, Oct 13 = DOY 286
day_labels = {285: '2022-10-12', 286: '2022-10-13'}

for doy_target in [285, 286]:
    date_str = day_labels[doy_target]
    date_tag = date_str.replace('-', '')
    print(f'\n  {date_str} (DOY {doy_target}):')

    mask = (year == 2022) & (np.floor(day) == doy_target)
    n = mask.sum()
    print(f'    {n} measurements')

    if n == 0:
        print('    No data!')
        continue

    xco_day = xco[mask]
    xco_err_day = xco_err[mask]
    day_day = day[mask]
    hr_day = hour[mask]
    prior_day = prior_co[mask]

    # Column time series
    doy = day_day + hr_day / 24.0

    fig, ax1 = plt.subplots(1, 1, figsize=(10, 5))
    ax1.errorbar(doy, xco_day * 1e18, yerr=xco_err_day * 1e18,
                 fmt='o', markersize=4, capsize=2, alpha=0.7)
    ax1.set_xlabel(f'Day of Year 2022 ({date_str})', fontsize=11)
    ax1.set_ylabel('XCO (molec/cm$^2$)', fontsize=11)
    ax1.set_title(f'TCCON Hefei — CO Total Column, {date_str}', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, f'fig_tccon_column_{date_tag}.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'    -> fig_tccon_column_{date_tag}.png')

    # Profile figure (a priori profile, already in ppb and hPa)
    mean_prior = np.nanmean(prior_day, axis=0)  # already in ppb
    p_hpa = ak_pressure  # already in hPa

    # Only keep pressure >= 10 hPa (upper levels have extreme CO >1000 ppb due to mesospheric chemistry)
    keep = p_hpa >= 10
    mean_prior = mean_prior[keep]
    p_hpa = p_hpa[keep]

    # Sort by pressure descending
    idx = np.argsort(p_hpa)[::-1]
    p_sorted = p_hpa[idx]
    prior_sorted = mean_prior[idx]

    fig, ax = plt.subplots(1, 1, figsize=(6, 8))
    ax.plot(prior_sorted, p_sorted, 'b-', linewidth=2)
    ax.set_xlabel('CO (ppb)', fontsize=11)
    ax.set_ylabel('Pressure (hPa)', fontsize=11)
    ax.set_title(f'TCCON Hefei — A Priori CO Profile, {date_str}', fontsize=12, fontweight='bold')
    ax.set_yscale('log')
    ax.set_ylim(1000, 10)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, f'fig_tccon_profile_{date_tag}.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'    -> fig_tccon_profile_{date_tag}.png')
    print(f'    Profile CO range: {prior_sorted.min():.0f} - {prior_sorted.max():.0f} ppb')

print('\nTCCON done.')
