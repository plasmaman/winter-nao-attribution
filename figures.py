"""Plot the six manuscript figures from the attribution results."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from scipy.stats import linregress, pearsonr, spearmanr

from attr3_clean import REGIONS, LABELS

FS = 11
FIGWIDTH = 6.5
DPI = 300
colors = {
    'NAO': 'k', 'SPV': '#009E73', 'NASG': '#0072B2',
    'BKS SIC': '#56B4E9', 'N34': '#D55E00', 'DMI': '#E69F00',
    'Full model': 'k',
}


def configure_style():
    # Import registers the scientific colormaps used in the original figures.
    import cmcrameri.cm  # noqa: F401

    available = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        'font.family': 'Source Sans 3' if 'Source Sans 3' in available else 'DejaVu Sans',
        'font.size': FS - 1,
        'font.weight': 'normal',
        'axes.titlesize': FS,
        'axes.titleweight': 'medium',
        'axes.labelsize': FS - 1,
        'axes.labelweight': 'normal',
        'xtick.labelsize': FS - 1,
        'ytick.labelsize': FS - 1,
        'legend.fontsize': FS - 1,
        'figure.titlesize': FS + 1,
        'figure.titleweight': 'medium',
        'mathtext.fontset': 'stixsans',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


def savefig(output_dir, filename, **kwargs):
    plt.savefig(Path(output_dir) / filename, **kwargs)
    plt.close()


def plot_reconstruction(years, nao_fixed, total_pred, predictors, contributions, output_dir):
    """Figure 1: reconstructed NAO and signed driver contributions."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw={'height_ratios': [1, 1.3]})
    ax1.plot(years, nao_fixed, 'k-', linewidth=2.0, label='Observed NAO', zorder=4)
    ax1.plot(years, total_pred, color='tab:red', linestyle='--', linewidth=2.0, label='Reconstruction', zorder=4)
    r_total = np.corrcoef(nao_fixed, total_pred)[0, 1]
    r_s = spearmanr(nao_fixed, total_pred)[0]
    ax1.set_ylabel('NAO index', fontsize=FS)
    ax1.legend(loc='lower left', fontsize=FS - 2)
    ax1.set_title(f'NAO reconstruction ($r = {r_total:.2f}$, $r_s = {r_s:.2f}$)', fontsize=FS)
    ax1.grid(True, axis='y', alpha=0.3)
    ax1.axhline(0, color='black', linewidth=0.5)
    ax1.tick_params(labelsize=FS - 1)
    ax1.text(-0.06, 0.95, 'a', transform=ax1.transAxes, fontsize=FS + 2, fontweight='bold')
    bar_width = 0.75
    bottom_pos = np.zeros(len(years))
    bottom_neg = np.zeros(len(years))
    for j, pred_name in enumerate(predictors):
        c = contributions[:, j]
        c_pos = np.maximum(c, 0)
        c_neg = np.minimum(c, 0)
        color = colors.get(pred_name, '.5')
        label = LABELS.get(pred_name, pred_name)
        ax2.bar(years, c_pos, bottom=bottom_pos, width=bar_width, color=color, label=label, zorder=2)
        ax2.bar(years, c_neg, bottom=bottom_neg, width=bar_width, color=color, zorder=2)
        bottom_pos += c_pos
        bottom_neg += c_neg
    ax2.set_ylabel('Contributions to NAO', fontsize=FS)
    ax2.axhline(0, color='black', linewidth=0.5)
    ax2.grid(True, axis='y', alpha=0.3, zorder=0)
    ax2.tick_params(labelsize=FS - 1)
    ax2.text(-0.06, 0.95, 'b', transform=ax2.transAxes, fontsize=FS + 2, fontweight='bold')
    ax2.legend(loc='upper right', ncol=5, fontsize=8)
    ax2.set_xlim([years[0] - 0.7, years[-1] + 0.7])
    ax2.set_ylim([-2.4, 2.4])
    tick_years = range(1980, 2026, 5)
    year_labels = [f'{int(y)}/{int(y + 1) % 100:02d}' for y in tick_years]
    ax2.set_xticks(tick_years, year_labels, rotation=45)
    for ax in (ax1, ax2):
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        for year in years:
            ax.axvline(year, color='0.5', linewidth=0.3, alpha=0.2, zorder=0)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.94, hspace=0.08)
    savefig(output_dir, 'attr.png', dpi=300, bbox_inches='tight')


def plot_error_bins(nao_fixed, total_pred, predictors, contributions, output_dir, include_max=False):
    """Figure 2: mean absolute errors grouped by observed NAO amplitude."""
    fig, ax = plt.subplots(figsize=(10, 4))
    n_bins = 6
    keys = predictors + ['Full model']
    error = {p: np.abs(nao_fixed - contributions[:, j]) for j, p in enumerate(predictors)}
    total_error = np.abs(nao_fixed - total_pred)
    error['Full model'] = total_error
    mae = np.mean(total_error)
    n_predictors = len(keys)
    bar_width = 0.1
    group_spacing = 0.8
    nao = np.abs(nao_fixed)
    bin_edges = np.percentile(nao, np.linspace(0, 100, n_bins + 1))
    bin_indices = np.digitize(nao, bin_edges) - 1
    # The original plot excluded the maximum because digitize returns n_bins.
    # Retain that behavior unless the explicit correction is requested.
    if include_max:
        bin_indices = np.minimum(bin_indices, n_bins - 1)
    group_positions = np.arange(n_bins) * group_spacing
    for idx, pred in enumerate(keys):
        e = error[pred]
        print('MAE vs. abs(NAO):', pred, pearsonr(e, np.abs(nao_fixed)))
        bin_errors = np.array([np.mean(e[bin_indices == j]) for j in range(n_bins)])
        x_positions = group_positions + (idx - (n_predictors - 1) / 2) * bar_width
        ax.bar(x_positions, bin_errors, width=bar_width, label=LABELS.get(pred, pred), color=colors[pred], alpha=1, edgecolor='black', linewidth=0.5)
    ax.axhline(0, color='k', linestyle='-', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xlabel('Absolute NAO index bin edges', fontsize=FS)
    ax.set_ylabel('Mean absolute error', fontsize=FS)
    ax.set_title('Relationships between mean absolute errors and the absolute NAO index', fontsize=FS + 1)
    ax.set_xticks(group_positions)
    bin_labels = [f'[{bin_edges[i]:.1f}, {bin_edges[i + 1]:.1f}]' for i in range(n_bins)]
    ax.set_xticklabels(bin_labels)
    ax.tick_params(axis='x', labelsize=FS - 1)
    ax.tick_params(axis='y', labelsize=FS - 1)
    ax.axhline(mae, color='k', linestyle='--', linewidth=0.75, label='MAE (full model)')
    ax.legend(fontsize=FS - 1, ncol=4)
    plt.tight_layout()
    savefig(output_dir, 'error_bins.png', dpi=300, bbox_inches='tight')


def plot_coherence(nao_fixed, quadrants, output_dir):
    """Figure 3: coherence and total contribution magnitude."""
    C, M = quadrants['C'], quadrants['M']
    means = quadrants['means']
    p_hh, p_ll = quadrants['p_cells']
    p_vals = np.array([[np.nan, p_hh], [p_ll, np.nan]])
    C_med = np.median(C)
    abs_nao = np.abs(nao_fixed)
    fig, ax = plt.subplots(figsize=(5, 5.5))
    ax.set_box_aspect(1)
    norm = Normalize(vmin=0, vmax=np.max(abs_nao))
    sc = ax.scatter(M, C, c=abs_nao, cmap='cmc.batlow_r', norm=norm, s=45, marker='o', edgecolor='k', linewidth=0.6, zorder=3)
    ax.axvline(np.median(M), color='k', linestyle='--', linewidth=1.2, alpha=0.7, zorder=2)
    ax.axhline(np.median(C), color='k', linestyle='--', linewidth=1.2, alpha=0.7, zorder=2)
    xmin, xmax = ax.get_xlim()
    ymin, ymax = (-0.1, 1.05)
    ax.set_ylim([ymin, ymax])
    for i, c_label in enumerate(['High C', 'Low C']):
        for j, m_label in enumerate(['Low M', 'High M']):
            xpos = xmin + 0.05 if j == 0 else xmax - 0.05
            ypos = (C_med + ymax) / 2 if i == 0 else (ymin + C_med) / 2
            if i > 0:
                ypos = 0

            def fmt_p(p):
                return '$p<0.001$' if p < 0.001 else f'$p={p:.3f}$'
            p_txt = fmt_p(p_vals[i, j]) if not np.isnan(p_vals[i, j]) else ''
            label = '$\\overline{|I_\\mathrm{NAO}|}=%.2f$' % means[i, j]
            if p_txt:
                label += '\n' + p_txt
            ax.text(xpos, ypos, label, ha='left' if j == 0 else 'right', va='center_baseline', fontsize=FS - 2, color='0.2', zorder=5, bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='0.5', linewidth=0.6, alpha=0.75))
    ax.set_xlabel('Total contribution magnitude $M$', fontsize=FS)
    ax.set_ylabel('Coherence $C$', fontsize=FS)
    ax.tick_params(labelsize=FS - 2)
    ax.grid(True, alpha=0.2)
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.22, top=0.96)
    cax = fig.add_axes([0.22, 0.1, 0.65, 0.02])
    cbar = fig.colorbar(sc, cax=cax, orientation='horizontal')
    cbar.ax.tick_params(labelsize=FS - 2)
    cbar.set_label('Absolute NAO index ($|I_\\mathrm{NAO}|$)', fontsize=FS)
    savefig(output_dir, 'coherence_magnitude.png', dpi=300)


def plot_periods(period_table, predictors, output_dir):
    """Figure 4: regression coefficients and usefulness by subperiod."""
    groups = list(period_table.groupby('period', sort=False))
    period_labels = [f'{period} ($R^2={int(group.model_r2.iloc[0]*100+0.5)}$%)'
                     for period, group in groups]
    b_periods = np.stack([group.coefficient.to_numpy() for _, group in groups])
    delta_r2_periods = np.stack([group.delta_r2_pp.to_numpy() for _, group in groups])
    x = np.arange(len(groups))
    n_pred = len(predictors)
    width = 0.8 / n_pred
    fig, ax = plt.subplots(figsize=(10, 5))
    ax2 = ax.twinx()
    for j, pred in enumerate(predictors):
        offset = (j - (n_pred - 1) / 2) * width
        xpos = x + offset
        mult = -1 if pred in ('N34',) else 1
        lbl = LABELS.get(pred, pred)
        if mult < 0:
            lbl = '$(-1)\\times$' + lbl
        ax.bar(xpos, b_periods[:, j] * mult, width=width, edgecolor='k', color=colors.get(pred, 'gray'), label=lbl, zorder=2)
        ax2.plot(xpos, delta_r2_periods[:, j], linestyle='none', marker='*', markersize=12, markerfacecolor='brown', markeredgecolor='k', zorder=4, label=None if j > 0 else '$\\Delta R^2_i$')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_ylabel('Regression coefficient $\\hat{b}_i$', fontsize=FS)
    ax2.set_ylabel('Usefulness metric $\\Delta R_i^2$', fontsize=FS)
    ax.set_xticks(x)
    ax.set_xticklabels(period_labels)
    fig.canvas.draw()
    y1min, y1max = ax.get_ylim()
    y1max *= 1.15
    ax.set_ylim(y1min, y1max)
    dmax = np.nanmax(delta_r2_periods)
    zero_frac = (0 - y1min) / (y1max - y1min)
    y2max = dmax * 1.15
    y2min = -zero_frac * y2max / (1 - zero_frac)
    ax2.set_ylim(y2min, y2max)
    ticks1 = ax.get_yticks()
    ticks1 = ticks1[(ticks1 >= y1min) & (ticks1 <= y1max)]
    frac = (ticks1 - y1min) / (y1max - y1min)
    ticks2 = y2min + frac * (y2max - y2min)
    ax2.set_yticks(ticks2)
    ax.grid(True, axis='y', alpha=0.3)
    ax2.grid(False)
    ax.tick_params(labelsize=FS)
    ax2.tick_params(labelsize=FS)
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, fontsize=FS - 1, loc='upper center', ncol=6)
    plt.title('Regression coefficients $\\hat{b}_i$ (left $y$-axis) and usefulness metric $\\Delta R^2_i$ (right $y$-axis) by period', fontsize=FS + 1)
    plt.tight_layout()
    savefig(output_dir, 'b_delta_r2_periods.png', dpi=300)


def plot_index_series(years, I, predictors, output_dir):
    """Figure A2: standardized indices and linear trends."""
    fig, axes = plt.subplots(2, 3, figsize=(FIGWIDTH, FIGWIDTH * 0.5), sharey=True, sharex=True)
    axes = axes.flatten()
    keys = ['NAO'] + predictors
    xticks = range(1980, 2030, 10)
    xtick_labels = [f'{y}/{(y + 1) % 100:02d}' for y in xticks]
    yy = np.arange(len(years))
    for i, key in enumerate(keys):
        ax = axes[i]
        letter_index = i
        slope, intercept, r_value, p_value, std_err = linregress(yy, I[key])
        sig = '***' if p_value < 0.01 else '**' if p_value < 0.05 else '*' if p_value < 0.1 else 'ns'
        print(f'{key:20s}: slope={slope:8.5f}/yr, p={p_value} {sig}')
        a = I[key]
        ax.plot(years, a, c=colors[key], lw=1.5)
        ax.plot(years, intercept + yy * slope, '--', c='k', lw=1)
        if i % 3 == 0:
            ax.set_ylabel('Index (SD)', fontsize=FS - 1)
        ax.set_title(LABELS.get(key, key), fontsize=FS - 2)
        ax.grid(True, alpha=0.3, linestyle=':')
        ax.tick_params(labelsize=FS - 3)
        if i >= 3:
            ax.set_xticks(xticks, xtick_labels, rotation=45)
        ax.text(0, 1.03, f'{chr(97 + letter_index)}', transform=ax.transAxes, fontsize=FS + 1, fontweight='bold', va='bottom', ha='left')
    for ax in axes[len(keys):]:
        ax.set_visible(False)
    plt.tight_layout()
    savefig(output_dir, 'timeseries.png', dpi=DPI)


def draw_region(ax, name):
    """Draw the index region along parallels and meridians."""
    import cartopy.crs as ccrs

    (lat_min, lat_max), (lon_min, lon_max) = REGIONS[name]
    for lon in (lon_min, lon_max):
        ax.plot(np.full(lat_max - lat_min + 1, lon), np.arange(lat_min, lat_max + 1),
                color='k', linewidth=1, transform=ccrs.PlateCarree())
    for lat in (lat_min, lat_max):
        ax.plot(np.arange(lon_min, lon_max + 1), np.full(lon_max - lon_min + 1, lat),
                color='k', linewidth=1, transform=ccrs.PlateCarree())


def plot_patterns(patterns, output_dir):
    """Figure A1: NAO and SPV covariance patterns and NASG boxes."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.path as mpath
    from matplotlib.patches import Circle

    plot_info = {}
    for key, lat_bounds, lon_bounds, vmax, title, units in [
        ('NAO', (10, 90), (-180, 180), 5, 'NAO', 'SLP (hPa)'),
        ('SPV', (45, 90), (-180, 180), 300, 'SPV EOF1', 'GPH (m)'),
        ('NASG', (25, 70), (-75, 20), 0.4, 'NASG', 'SST (K)'),
    ]:
        field, lon, lat = patterns[key]
        if key == 'NAO':
            field = field / 100.0
        iy = (lat >= lat_bounds[0]) & (lat <= lat_bounds[1])
        ix = (lon >= lon_bounds[0]) & (lon <= lon_bounds[1])
        xx, yy = np.meshgrid(lon[ix], lat[iy])
        field = field[iy, :][:, ix]
        if key in ('NAO', 'SPV'):
            # Close the seam at the dateline, as in the original map.
            xx = np.column_stack([xx, np.full(xx.shape[0], 179.99)])
            yy = np.column_stack([yy, yy[:, 0]])
            field = np.column_stack([field, field[:, 0]])
        plot_info[key] = dict(zi=field, vmax=vmax, title=title, cbar_text=units, grid=(xx, yy))

    fig = plt.figure(figsize=(FIGWIDTH, FIGWIDTH * 0.43))
    subplotcount = 0
    for key, info in plot_info.items():
        zi = info['zi']
        title = info['title']
        xi, yi = info['grid']
        cbar_text = info['cbar_text']
        vmax = info['vmax']
        proj = ccrs.NorthPolarStereo() if key in ['NAO', 'SPV'] else ccrs.PlateCarree()
        ax = fig.add_subplot(1, 3, subplotcount + 1, projection=proj)
        colorbar_orientation = 'horizontal'
        if key in ['NAO', 'SPV']:
            ax.set_box_aspect(1)
        else:
            ax.set_aspect('auto')
        levels = np.linspace(-vmax, vmax, 21)
        if key in ['NAO', 'SPV']:
            im = ax.contourf(xi, yi, zi, cmap='cmc.vik', levels=levels, extend='both', transform=ccrs.PlateCarree())
            theta = np.linspace(0, 2 * np.pi, 100)
            center, radius = ([0.5, 0.5], 0.5)
            verts = np.vstack([np.sin(theta), np.cos(theta)]).T
            circle_path = mpath.Path(verts * radius + center)
            ax.set_boundary(circle_path, transform=ax.transAxes)
            circle_outline = Circle((0.5, 0.5), 0.5, transform=ax.transAxes, fill=False, edgecolor='black', linewidth=1.5, zorder=10)
            ax.add_patch(circle_outline)
            ax.spines['geo'].set_visible(False)
        else:
            ax.pcolormesh(xi, yi, zi, vmin=-vmax, vmax=vmax, shading='auto', cmap='cmc.vik', transform=ccrs.PlateCarree())
            im = ax.contourf(xi, yi, zi, cmap='cmc.vik', levels=levels, extend='both', transform=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND, facecolor='#c8b89a', zorder=2)
        if key == 'SPV':
            for lon in range(-180, 181):
                ax.plot([lon, lon + 1], [60, 60], color='k', linewidth=1, linestyle='--', transform=ccrs.PlateCarree())
        elif key == 'NAO':
            draw_region(ax, key)
        else:
            for r in ['north_box', 'south_box']:
                draw_region(ax, r)
        ax.coastlines(linewidth=0.5, color='black')
        cbar = plt.colorbar(im, ax=ax, orientation=colorbar_orientation, pad=0.05, shrink=0.6, extend='both', ticks=[-vmax, 0, vmax])
        cbar.set_label(cbar_text, fontsize=FS - 1)
        cbar.ax.tick_params(labelsize=FS - 2)
        ax.set_title(title, fontsize=FS)
        tkw = {'fontsize': FS + 1, 'fontweight': 'bold', 'va': 'bottom', 'ha': 'left'}
        ax.text(0, 1.03, f'{chr(97 + subplotcount)}', transform=ax.transAxes, **tkw)
        subplotcount += 1
    plt.tight_layout()
    fname = f'patterns.png'
    savefig(output_dir, fname, dpi=DPI, bbox_inches='tight')


