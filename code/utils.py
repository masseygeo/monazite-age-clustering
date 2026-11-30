
import pandas as pd


# import numpy as np
# from scipy.stats import norm, gaussian_kde, t, chi2
# import matplotlib.pyplot as plt
# from matplotlib.patches import Patch, Rectangle
# from sklearn.cluster import KMeans
# from sklearn.mixture import GaussianMixture
# from sklearn.cluster import DBSCAN



# list of structural tectonic zones west to east
analysis_zones = ['MDHSZ', 'GS', 'CBSZ', 'CMZI (Grt)', 'CMZI (Crd)']



def save_labels(
        df, 
        output_path, 
        sample_cols=['sample', 'analysis_zone', 'lithology', 'mnz', 'domain_reclassified'], 
        age_cols=['age', 'error'],
        label_cols=['label'],
        additional_cols=None
        ):

    cols = sample_cols + (additional_cols or []) + age_cols + label_cols
    output = df[cols]
    output.to_csv(output_path, index=False)



def reorder_cluster_labels(df, label_col='label', age_col='age'):

    means = (
        df.loc[df[label_col] != -1]
        .groupby(label_col)[age_col]
        .mean()
        .sort_values()
    )

    mapper = {old: new for new, old in enumerate(means.index)}
    mapper[-1] = -1

    df[label_col] = df[label_col].map(mapper)

    return df







def horizontal_stack(ax, k_label, y_pos, counts_dict, color_map, second_arr):
    """
    Render a label, a 0-1 stacked percentage bar, and an overlaid horizontal boxplot. This overlay approach avoids the small pixel misalignments seen with `twiny()`.

    This draws two visual layers that share the same y-space:
    1. On the base axis `ax` (x-scale = 0-1), it places a label at `y_pos`
        and a stacked bar just below it whose segment widths are the category
        percentages from `counts_dict` and colors from `color_map`.
    2. On a transparent overlay axis (created once as `ax._box_overlay` and
        reused), it draws a horizontal boxplot of `second_arr` using an independent
        x-scale (e.g., Y2O3 values) while keeping y aligned with the base axis.
    
    Args:
        ax (matplotlib.axes.Axes): Parent axis on which the stacked bar and label
            are drawn. An overlay axis is created/reused and stored as `ax._box_overlay`.
            The base axis x-limits are set to [-0.1, 1.1] and x-ticks are hidden.
        k_label (int): Zero-based cluster index; displayed as "Cluster {k_label+1}".
        y_pos (float): Baseline y position (in data units) for the label. The stacked
            bar is drawn from y ≈ `y_pos+12` down to y ≈ `y_pos+2`. The boxplot is
            centered above them at y ≈ `y_pos+19` (clamped to the panel's y-limits).
        counts_dict (Mapping[str, int]): Mapping of category:count used to compute
            segment percentages for the stacked bar (width = count/total).
        color_map (Mapping[str, color]): Mapping of category:matplotlib color used
            for the stacked bar segments.
        second_arr (array-like of float): Continuous values to summarize with a
            horizontal boxplot on the overlay axis (e.g., Y2O3).

    Returns:
        None: The function modifies `ax` (and its cached overlay axis) in place.
    """

    ##### stacked bar chart
    # format axis 1 for stacked bar chart...
    ax.set_xlim(-0.1, 1.1)                                                    # set limits
    ax.set_xticks([])                                                         # remove x ticks
    ax.tick_params(axis='y', which='major', length=0.0001, labelleft=False)   # minimize tick marks
    ax.grid(False)                                                            # turn off grid

    # plot cluster name at y position...
    cluster_label = f"Cluster {k_label+1}"                                # create string label (group+1 not start at 0)
    ax.text(x=0, y=y_pos, s=cluster_label, fontsize=7, weight='bold')     # plot text

    # plot stacked bar chart...
    total = sum(counts_dict.values())                                      # sum total samples in dictionary
    x0 = 0                                                                 # start position of stacked bar
    
    # iterate through dictionary...
    for tex, count in counts_dict.items():
        x1 = count / total                                                 # end position of bar part (percent of total)
        count_bar = Rectangle(xy=(x0, y_pos+12), width=x1, height=-10,     # lower left start position, horizontal width, vertical height
                              facecolor=color_map[tex],                    # map to dictionary for clusters/components colors
                              linewidth=0.5, edgecolor='k')                # outline
        ax.add_patch(count_bar)                                            # add bar part below text
        x0 += x1                                                           # update start position for next bar part


    ##### setup axis for boxplot
    # create transparent overlay on top of ax...
    # NOTE: for some reason using ax.twiny was creating slight mismatch on y axis (annoying but not signficant) - this fixes it
    # setup custom attribute to ax first time...
    if not hasattr(ax, "_box_overlay"):
        box_ax = ax.figure.add_axes(ax.get_position(), frameon=False)   # same rectangle as ax (no sharing)
        box_ax.set_yticks([])                                           # turn off y ticks
        box_ax.set_xticks([])                                           # turn off x ticks
        box_ax.patch.set_alpha(0.0)                                     # make overlay transparent (important)
        box_ax.set_zorder(ax.get_zorder() + 1)                          # draw on top of ax
        ax._box_overlay = box_ax                                        # stash for re-use
    
    # update custom attribute with new positioning on the new parent ax...
    else:
        box_ax = ax._box_overlay
        box_ax.set_position(ax.get_position())                          # keep aligned if layout moved ax

    # hides spines/ticks/labels; the patch stays, but we set it transparent above
    box_ax.set_axis_off()

    # keep overlay in sync with parent limits but NOT shared
    box_ax.set_ylim(ax.get_ylim())                     # same y-space as ax parent
    box_ax.set_xlim(-0.1, np.max(second_arr) + 0.2)    # different x-space

    # clamp to stay within y-lims...
    ylo, yhi = box_ax.get_ylim()
    pos = max(min(y_pos + 19, max(ylo, yhi) - 1), min(ylo, yhi) + 1)


    ##### boxplot
    # normalize second_arr to [0, 1]
    # scaled_arr = (second_arr - np.min(second_arr)) / (np.max(second_arr) - np.min(second_arr))

    if len(second_arr) == 1:
        scaled_arr = second_arr.astype(float)   # keep actual value
        # box_ax.set_xlim(second_arr[0] - 0.5, second_arr[0] + 0.5)  # give it a little space
    else:
        rng = np.ptp(second_arr)
        scaled_arr = (second_arr - np.min(second_arr)) / rng
        # box_ax.set_xlim(0, 1)

    # draw the boxplot on the overlay axis
    # box_ax.boxplot(second_arr, positions=[pos], vert=False, widths=10, patch_artist=True,
    #     boxprops=dict(facecolor='tab:blue', color='k', linewidth=0.5),
    #     medianprops=dict(color='k', linewidth=0.5),
    #     whiskerprops=dict(color='k', linewidth=0.5),
    #     capprops=dict(color='k', linewidth=0.5),
    #     flierprops=dict(color='k', markersize=2, linewidth=0.25, markerfacecolor='k')
    # )
    box_ax.boxplot(scaled_arr, positions=[pos], vert=False, widths=10, patch_artist=True,
        boxprops=dict(facecolor='tab:blue', color='k', linewidth=0.5),
        medianprops=dict(color='k', linewidth=0.5),
        whiskerprops=dict(color='k', linewidth=0.5),
        capprops=dict(color='k', linewidth=0.5),
        flierprops=dict(color='k', markersize=2, linewidth=0.25, markerfacecolor='k')
    )

    # set overlay axis to 0–1 for x, but keep same y-lims as parent
    box_ax.set_xlim(-0.1, 1.1)
    box_ax.set_ylim(ax.get_ylim())
    



def plot_components_panel(ax, x_components, y_timeline):
    """Plot GMM component density curves against age on a twin x-axis.

    Plots each component's density (x) versus age (y) on the provided Matplotlib Axes (typically created via ``ax.twiny()``). Styles the
    panel to be annotation-like (no ticks/axis frame).

    Args:
        ax (matplotlib.axes.Axes): Target axes (usually ``twiny()`` of a main axis).
        x_components (Sequence[np.ndarray]): Iterable of 1D arrays, each the
            density values for a single GMM component, sampled along ``y_timeline``.
            All arrays must be the same length as ``y_timeline``.
        y_timeline (np.ndarray): 1D array of ages (e.g., Ma) corresponding to
            each column of ``x_components``.

    Returns:
        matplotlib.axes.Axes: The input axes after plotting and styling.
    """

    # plot age vs. component density curves...
    for _, c in enumerate(x_components):
        ax.plot(c, y_timeline, color='k', linewidth=1.5, linestyle='--')

    # stylize axes...
    ax.set_xlim(0, np.max(x_components))                                       # set x limits
    ax.set_xticks([])                                                          # turn off x tick marks
    ax.tick_params(axis='y', which='major', length=0.0001, labelleft=False)    # minimize y tick marks
    ax.grid(False)                                                             # explicitly turn off grid lines
    ax.set_axis_off()                                                          # turn off axis lines




def dbscan_processing(df, eps, min_samples):
    """
    Cluster ages using DBSCAN and remap labels chronologically.

    Applies DBSCAN to the 'age' column of the input DataFrame, assigns cluster labels, and remaps them in chronological order based on
    mean age (youngest cluster = 0, oldest cluster = K-1). Noise points (-1 from DBSCAN) are temporarily mapped to the end for sorting, then
    restored to -1 so they appear last in the sorted DataFrame.

    Args:
        df (pandas.DataFrame): Input DataFrame containing:
            - 'age' (float): Sample ages.
            - 'error' (float): Sample age errors (1 sigma SE).
        eps (float): The DBSCAN neighborhood radius.
        min_samples (int): Minimum number of samples required in a 
            neighborhood to form a core point.

    Returns:
        pandas.DataFrame: DataFrame with a new column:
            - 'labels' (int): chronological cluster assignments 
              (0 = youngest, K-1 = oldest, -1 = noise).
        The DataFrame is sorted by label (with noise last) and then by
        'error', with the index reset.
    """

    ##### DBSCAN MODEL
    # extract age array
    ages = df['age'].to_numpy().reshape(-1, 1)

    # fit DBSCAN model
    dbs = DBSCAN(eps=eps, min_samples=min_samples).fit(ages)


    ##### UPDATE DF...
    # attach cluster labels
    df['labels'] = dbs.labels_

    # calculate mean age per cluster (exclude noise = -1)
    means = (df.loc[df['labels'] != -1].groupby('labels')['age'].mean().sort_values())

    # calculate total number of real clusters (not noise)
    K = len(means)

    # build mapper between original and new labels...
    remap = {old: new for new, old in enumerate(means.index)}    # map to real clusters
    remap[-1] = K                                                # map to noise (highest value)
    df['labels'] = df['labels'].map(remap).astype(int)           # re-map labels & keep noise as -1

    df.sort_values(['labels', 'error'], inplace=True)            # sort by label order (ascending) and then error
    df.reset_index(drop=True, inplace=True)                      # reset index
    df.loc[df['labels']==K, 'labels'] = -1                       # replace noise back with -1

    return df