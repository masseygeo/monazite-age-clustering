
from utils import analysis_zones

import numpy as np
from scipy.stats import norm, gaussian_kde
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator, MaxNLocator



timeline = (210, 450)


column_text_params = {
    'fontsize': 6, 
    'ha': 'center', 
    'va': 'top', 
    'linespacing':1.1, 
    'style': 'italic'
    }


# color mappeer for monazite zoning
domain_colors = {
    'core': '#239BA7', 
    'overgrowth': '#ECECBB', 
    'rim': '#E1AA36'
    }


# # color mapper for age populations
# cluster_colors = {
#     0:'#ff595e', 
#     1:'#ff924c', 
#     2:'#ffca3a', 
#     3:'#c5ca30', 
#     4:'#8ac926', 
#     5:'#52a675',
#     6:'#1982c4',
#     7:'#4267ac',
#     8:'#6a4c93',
#     9:'#2c4875',
#     10:'#00202e',
#     -1:'#eaeaea'
#     }

# color mapper for age populations
cluster_colors = {
    0:'#ff595e', 
    1:'#ff924c', 
    # 2:'#ffca3a', 
    # 3:'#c5ca30', 
    # 4:'#8ac926', 
    2:'#52a675',
    3:'#1982c4',
    # 7:'#4267ac',
    4:'#6a4c93',
    # 9:'#2c4875',
    5:'#00202e',
    -1:'0.7'
    }


def setup_plot_by_zone(methdod_label, zones=analysis_zones, timeline=timeline):
    
    n = len(zones)
    width_ratios = [1, 0.5, 1, 0.1] * n
    width_ratios = width_ratios[:-1]
    fig = plt.figure(figsize=(2.6*n, 5))
    gs = fig.add_gridspec(nrows=1, ncols=len(width_ratios), width_ratios=width_ratios, wspace=0)
    axes = {}
    shared_ax = None
    for i, zone in enumerate(zones):
        zone_axes = []
        for j in range(3):
            ax = fig.add_subplot(gs[0, i * 4 + j], sharey=shared_ax)
            ax.tick_params(axis='x', length=0)
            if shared_ax is None:
                shared_ax = ax
                ax.tick_params(axis='y', labelsize=6)
                ax.set_yticks(np.arange(timeline[0], timeline[1], 10))
            else:
                ax.tick_params(axis='y', labelleft=False, length=0)
            if j != 1:
                ax.grid(axis='y', color='0.5', linestyle='--', linewidth=0.25)
                ax.set_axisbelow(True)
            zone_axes.append(ax)
        axes[zone] = zone_axes
        axes[zone][1].set_title(zone, fontsize=10, weight='bold')
    shared_ax.set_ylim(timeline[::-1])
    fig.text(1, 0.5, methdod_label, rotation=270, ha='center', va='center', fontsize=10, fontweight='bold')

    return fig, axes



def plot_pdf(df, ax, col_title, color_col='domain_reclassified',  manual_boundaries=None):

    if color_col == "domain_reclassified":
        color_map = domain_colors
    elif color_col == "label":
        color_map = cluster_colors
    
    sample_max = 0.0
    for _, row in df.iterrows():
        mean = row['age']                                           # sample mean
        error = row['error']                                        # sample error (1 sigma)
        label = row['label']                  
        symbology = row[color_col]                                  # symbology attribute
        t = np.linspace(mean - 4 * error, mean + 4 * error, 100)    # 4 sigma PDF range
        density = norm.pdf(t, mean, error)                          # calculate density curve
        sample_max = max(sample_max, density.max())                 # update sample_max
        if label == -1:
            color = '#eaeaea'
        else:
            color = color_map[symbology]
        ax.fill_between(density, t, color=color, linewidth=0.25, edgecolor='k')
        # ax.set_xlim(0, sample_max+0.01)

    if manual_boundaries is not None:
        for (lower, upper) in manual_boundaries:
            if lower is not None:
                ax.axhline(lower, linestyle=':', color='k', linewidth=0.5)
            if upper is not None:
                ax.axhline(upper, linestyle=':', color='k', linewidth=0.5)

    ax.set_xlim(0, sample_max+0.01)
    ax.tick_params(axis='x', labelbottom=False, length=0)
    ax.text(0.5, 0.99, col_title, transform=ax.transAxes, bbox=dict(facecolor='white', edgecolor='none', pad=2), **column_text_params)



def plot_pdp(df, ax, timeline=timeline):

    ages = df['age'].to_numpy()
    errors = df['error'].to_numpy()
    t = np.linspace(timeline[0], timeline[-1], 1000)
    ax2 = ax.twiny()

    # Calculate probability density distribution
    pdp = np.zeros_like(t)
    for age, err in zip(ages, errors):
        pdp += norm.pdf(t, loc=age, scale=err)
    pdp /= len(ages)
    pdp_max = pdp.max()

    ax2.plot(pdp, t, linewidth=1, color='red', label='PDP')
    ax2.set_xlim(0, pdp_max+0.001)
    ax2.set_axis_off()



def plot_compositions(df, ax, var_x, col_title, var_y='age', var_symbol='domain_reclassified'):

    xmin = df[var_x].min().item()
    xmax = df[var_x].max().item()
    symbols = df[var_symbol].unique()
    for symbol in symbols:
        subset = df[df[var_symbol] == symbol]
        compositions = subset[var_x]
        ages = subset[var_y]
        ax.scatter(compositions, ages, marker='o', s=25, color=domain_colors[symbol], edgecolors='k', linewidths=0.25)
    ax.margins(x=0.15, y=0)
    ax.set_xticks([xmin, xmax])
    ax.set_xticklabels([round(xmin, 1), round(xmax, 1)], fontsize=6, rotation=90)
    labels = ax.get_xticklabels()
    labels[0].set_ha('left')
    labels[-1].set_ha('right')
    ax.grid(axis='x', color='0.5', linestyle='--', linewidth=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', pad=-12)
    ax.text(0.5, 0.99, col_title, transform=ax.transAxes, bbox=dict(facecolor='white', edgecolor='none', pad=2), **column_text_params)



def plot_cluster_dates(df, ax, col_title, var_labels='label', var_age='age', var_error='error', color_mapper=cluster_colors):

    df = df.sort_values([var_labels, var_age]).copy()
    clusters = df[var_labels].unique()
    for cluster in clusters:
        subset = df[df[var_labels] == cluster]
        ages = subset[var_age]
        errors = subset[var_error]
        label = subset[var_labels].unique()[0]

        x = 0.05
        for age, error in zip(ages, errors):
            params = {'ecolor': color_mapper[label], 'elinewidth': 1.5}
            ax.errorbar(x, age, yerr=error, **params)
            x += 0.05
    ax.text(0.5, 0.99, col_title, transform=ax.transAxes, bbox=dict(facecolor='white', edgecolor='none', pad=2), **column_text_params)
    ax.tick_params(axis='x', labelbottom=False, length=0)



def plot_cluster_wma(df_wma, ax, cibounds, age_col='wma_age', ci_col='ci95', label_col='label', color_mapper=cluster_colors):

    y_top = 225
    y_bottom = cibounds[1] + 12.5
    
    for _, row in df_wma.iterrows():
        wma = row[age_col]
        ci95 = row[ci_col]
        mswd = row['mswd']
        pval = row['p_value']
        n = row['n']
        label = row[label_col]

        ##### plot ci95...
        y_low = wma - ci95
        y_high = wma + ci95
        ax.axhspan(y_low, y_high, xmin=0, xmax=1, facecolor=color_mapper[label], alpha=0.35, edgecolor='none')

        ##### plot wma...
        ax.axhline(y=wma, xmin=0, xmax=1, color='k', linewidth=1.5, linestyle='--')

        ##### plot ages & stats...
        age_label = fr"{round(wma)}$\pm${round(ci95)} Ma"
        stats_label = f"({round(mswd, 2)}, {round(pval, 2)}, {int(n)})"

        # determine text position
        if y_top + 15 > cibounds[0]:
            y = y_bottom
            y_bottom += 15
        else:
            y = y_top
            y_top += 15

        ax.text(0.5, y, age_label, transform=ax.get_yaxis_transform(), fontsize=8, fontweight='bold', color=color_mapper[label], ha='center', va='top')
        ax.text(0.5, y+7, stats_label, transform=ax.get_yaxis_transform(), fontsize=6, style='italic', ha='center', va='top')

        y += 15



def plot_kmeans_elbow(ax, clusters, inertias, silhouettes, title=None):

    # plot WCSS...
    ax.plot(clusters, inertias, marker='o', markersize=4, color='tab:blue', label='WCSS')

    # plot silhouette scores...
    ax2 = ax.twinx()
    ax2.plot(clusters, silhouettes, marker='^', markersize=4, color='0.75', label='Silhouette')

    # format x axis...
    ax.set_xlabel('Number of clusters (k)', fontsize=8)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.tick_params(axis='x', labelsize=6)

    # format WCSS axis...
    ax.set_ylabel('WCSS', fontsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x/1000:g}k' if abs(x) >= 1000 else f'{x:g}'))
    ax.tick_params(axis='y', labelsize=6, labelrotation=90)

    # format silhouette axis...
    ax2.set_ylabel('Silhouette score', fontsize=8)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))
    ax2.tick_params(axis='y', labelsize=6, labelrotation=90)

    # figure styling...
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc='upper right', bbox_to_anchor=(1, 1))
    ax2.legend(fontsize=8, frameon=False, loc='upper right', bbox_to_anchor=(1, 0.94))



def plot_gmm_bic(ax, clusters, bic, title):

    ax.plot(clusters, bic, marker='o', markersize=4, color='tab:blue')
    ax.set_xlabel('Number of components (k)', fontsize=8)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.tick_params(axis='x', labelsize=6)
    ax.set_ylabel('BIC', fontsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x/1000:g}k' if abs(x) >= 1000 else f'{x:g}'))
    ax.tick_params(axis='y', labelsize=6, labelrotation=90)
    ax.set_title(title, fontsize=10)



def plot_manual_ages(df, ax, manual_boundaries=None):

    if manual_boundaries is not None:
        plot_pdf(df, ax, manual_boundaries=manual_boundaries)
    else:
        plot_pdf(df, ax)
    plot_pdp(df, ax)
    ymin_idx = df['age'].idxmin()
    ymax_idx = df['age'].idxmax()
    ymin = df.loc[ymin_idx, 'age'] - (df.loc[ymin_idx, 'error']*3)
    ymax = df.loc[ymax_idx, 'age'] + (df.loc[ymin_idx, 'error']*3)
    ax.set_ylim(ymax, ymin)
    ax.tick_params(axis='y', labelsize=6)



def plot_dbscan_epsilon(df, ax, zone, epsilon_col='error', bins=range(15)):
    df = df.copy()
    x = df[epsilon_col].to_numpy()

    ax.hist(x, bins=bins, align='mid', edgecolor='k', linewidth=0.25)
    ax.set_title(zone, fontsize=10)
    ax.set_xlabel(r'EPMA domain SEM (1$\sigma$)', fontsize=8)
    ax.set_xlim(0)
    ax.set_xticks(bins)
    ax.set_xticklabels(bins, fontsize=6)
    ax.set_ylabel('Frequency', fontsize=8)
    ax.tick_params(axis='both', labelsize=6)

    ax2 = ax.twinx()
    kde_x = np.linspace(min(bins), max(bins), 1000)
    kde = gaussian_kde(x, bw_method=lambda kde: kde.scotts_factor() * 0.75)(kde_x)
    kde_mode_idx = np.argmax(kde)
    kde_mode = kde_x[kde_mode_idx]
    kde_label = f"KDE Mode: {round(kde_mode, 2)}"
    ax2.plot(kde_x, kde, linewidth=1, color='red')
    ax2.axvline(kde_mode, zorder=2, linestyle='--', color='red', linewidth=1.5, label=kde_label)
    ax2.set_ylabel('Probability density', fontsize=8)
    ax2.set_ylim(0, kde.max() * 1.1)
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax2.tick_params(axis='y', labelsize=6, rotation=90)
    ax2.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0.4, 1.02))



def plot_zoning_bar(ax, counts, y, color_mapper, height=10):
    proportions = counts / counts.sum()
    left = 0
    for domain, proportion in proportions.items():
        ax.barh(y, proportion, left=left, height=height, color=color_mapper[domain], edgecolor='k', linewidth=0.25)
        left += proportion


def plot_y_boxplot(ax, values, y, height=10):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return
    ax.boxplot(values, positions=[y], orientation='horizontal', widths=height, patch_artist=True,manage_ticks=False, 
               boxprops=dict(facecolor='0.7', color='k', linewidth=0.5), 
               medianprops=dict(color='k', linewidth=0.5), 
               whiskerprops=dict(color='k', linewidth=0.5), 
               capprops=dict(color='k', linewidth=0.5), 
               flierprops=dict(color='k', markersize=2, markerfacecolor='k')
               )
    ax.text(0.5, y + height / 2 + 2, f"{np.median(values):.1f} Wt%", transform=ax.get_yaxis_transform(),fontsize=6, ha='center', va='top', style='italic')




def plot_cluster_characteristics(df, df_wma, ax, col_title, zoning_colors=domain_colors, label_col='label', zoning_col='domain_reclassified', composition_col='Y', color_mapper=cluster_colors, min_samples=3):

    ##### identify clusters...
    counts = df[label_col].value_counts()
    labels = sorted(counts[(counts >= min_samples) & (counts.index != -1)].index)
    n_clusters = len(labels)
    if n_clusters == 0:
        return

    ##### setup axes...
    ax.set_xlim(-0.1, 1.1)
    ax.set_xticks([])

    box_ax = ax.twiny()
    box_ax.set_xlim(0, df[composition_col].max() * 1.1)
    box_ax.set_xticks([])
    box_ax.patch.set_visible(False)

    ##### determine vertical positions...
    y_min, y_max = 240, 430

    edges = np.linspace(y_min, y_max, n_clusters + 1)
    positions = (edges[:-1] + edges[1:]) / 2

    ##### plot cluster groups...
    for label, y in zip(labels, positions):
        subset = df[df[label_col] == label]
        counts = subset[zoning_col].value_counts()
        counts = counts.reindex(zoning_colors.keys(), fill_value=0)
        plot_zoning_bar(ax, counts, y - 6, zoning_colors)
        plot_y_boxplot(box_ax, subset[composition_col], y + 5)

        wma = df_wma.loc[df_wma[label_col] == label, 'wma_age'].iloc[0]

        ax.text(0.5, y - 13, f'{wma:.0f} Ma', transform=ax.get_yaxis_transform(), fontsize=8, fontweight='bold', color=color_mapper[label], ha='center', va='bottom')

    ax.text(0.5, 0.99, col_title, transform=ax.transAxes, bbox=dict(facecolor='white', edgecolor='none', pad=2), **column_text_params)



def plot_gmm_components(df_components, ax, weight_threshold=0.07):

    df_components = df_components[df_components['weight'] >= weight_threshold]
    ax2 = ax.twiny()

    for row in df_components.itertuples(index=False):
        mean = row.mean
        std = row.std
        weight = row.weight

        t = np.linspace(mean - 4 * std, mean + 4 * std, 100)
        density = weight * norm.pdf(t, loc=mean, scale=std)

        ax2.plot(
            density, t,
            linestyle=(0, (5, 2, 2, 2)),
            color='k'
        )

    ax2.set_xlim(left=0)
    ax2.set_autoscaley_on(False)
    ax2.xaxis.set_visible(False)
    # ax_gmm.set_xlim(0, ax_gmm.get_xlim()[1] * 2)

    # return ax2