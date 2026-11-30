# %%
from pathlib import Path
import sys
import logging
from copy import deepcopy

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import seaborn as sns

# Add parent and local directories to path for shared functions and J03/J04 helpers.
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from J15_shared_functions import (
    weighted_annualmean,
    get_weights_by_month2,
    compute_decadal2,
    load_data_with_configs,
    title_dict,
    CASE_CONFIGS_TEMPLATE,
)

from J03_CESM_OLR_ASR_plots_multiensemble import (
    plot_radiative_imbalance_annual,
    add_colorfill,
    add_arrow,
)

from J04_CESM_EEI_timeseries_multiensemble import (
    plot_eei_timeseries,
    remove_axis_text_objects,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# %%

DATA_ROOT = "/glade/work/jonahshaw/PRISM_data/spatial_averages_data/"
DATA_ROOT_OHC = "/glade/work/jonahshaw/PRISM_data/spatial_OHC_data/"

EARTH_RADIUS_CAM = 6.37122e6
EARTH_SA_CAM = 4 * np.pi * EARTH_RADIUS_CAM**2

FONTSIZE = 15

# Depth-layer styling from OHC_levels/OHC_plots.ipynb (shallow to deep).
OHC_LAYERS = ["0–300 m", "300–700 m", "700–2000 m", "below 2000 m"]
LAYER_COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
TOTAL_OHC_COLOR = "black"
MEMBER_RANGE_COLOR = "#898781"

# Shared limits from J04/J03, so all columns within each row are directly comparable.
SHARED_LIMITS = {
    "ax1_lims": (236, 245),
    "ax2_lims": (-5, 4),
    "axb1_lims": (285.0, 292.0),
    "axb2_lims": (0.0e9, 5e9),
    "scatter_lims": (235, 245),
}

# Future cases shown in J04's future plot and J03's future OLR/ASR plot.
FUTURE_CASES = [
    {
        "case_label": "CESM2-WACCM-HIST",
        "experiment": "b.e21.BWHIST.f09_g17.CMIP6-historical-WACCM.0??",
        "xlims": (1850, 2015),
        "preceding_case": None,
    },
    {
        "case_label": "CESM2_WACCM_SSP2-4.5",
        "experiment": "b.e21.BWSSP245cmip6.f09_g17.CMIP6-SSP2-4.5-WACCM.0??",
        "xlims": (2015, 2070),
        "preceding_case": "CESM2-WACCM-HIST",
    },
    {
        "case_label": "ARISE-SAI",
        "experiment": "b.e21.BW.f09_g17.SSP245-TSMLT-GAUSS-DEFAULT.0??",
        "xlims": (2015, 2070),
        "preceding_case": "CESM2-WACCM-HIST",
    },
    {
        "case_label": "ARISE-1.0",
        "experiment": "b.e21.BW.f09_g17.SSP245-TSMLT-GAUSS-LOWER-0.5.0??",
        "xlims": (2015, 2070),
        "preceding_case": "CESM2-WACCM-HIST",
    },
]

# %%

logging.info("Building atmospheric and OHC case configurations")
CASE_CONFIGS_ATM = deepcopy(CASE_CONFIGS_TEMPLATE)
CASE_CONFIGS_OCN = deepcopy(CASE_CONFIGS_TEMPLATE)

for config in CASE_CONFIGS_ATM.values():
    config["path"] = str(Path(DATA_ROOT) / config.pop("path"))
for config in CASE_CONFIGS_OCN.values():
    config["path"] = str(Path(DATA_ROOT_OHC) / config.pop("path"))

# Only keep the cases that are in FUTURE_CASES, so we don't load unnecessary data.
PLOT_CASES = [cfg["case_label"] for cfg in FUTURE_CASES]
for key in list(CASE_CONFIGS_ATM.keys()):
    if key not in PLOT_CASES:
        CASE_CONFIGS_ATM.pop(key)
for key in list(CASE_CONFIGS_OCN.keys()):
    if key not in PLOT_CASES:
        CASE_CONFIGS_OCN.pop(key)

data_varlist = ["FLNT", "FSNT", "TS"]
ohc_varlist = ["OHC", "OHC_global_mean"]
year_dim = "time"

logging.info("Loading atmospheric data")
data_dict = {}
for var in data_varlist:
    data_dict[var] = load_data_with_configs(
        CASE_CONFIGS_ATM,
        [var],
        year_dim=year_dim,
        load_into_memory=False,
    )

logging.info("Loading OHC data")
ohc_dict = load_data_with_configs(
    CASE_CONFIGS_OCN,
    ohc_varlist,
    year_dim=year_dim,
    load_into_memory=False,
)

# %%

colors = sns.color_palette("colorblind", n_colors=6)
colors = [colors[1], colors[3], "black", colors[2], colors[4], colors[0]]

fig = plt.figure(figsize=(20, 11))
gs = fig.add_gridspec(
    3,
    len(FUTURE_CASES),
    height_ratios=[0.8, 0.8, 1.0],
    hspace=0.2,
    wspace=0.2,
)
fig.subplots_adjust(left=0.08, right=0.90, top=0.94, bottom=0.08)

axes_top = [fig.add_subplot(gs[0, j]) for j in range(len(FUTURE_CASES))]
axes_mid = [fig.add_subplot(gs[1, j]) for j in range(len(FUTURE_CASES))]
axes_bottom = [fig.add_subplot(gs[2, j]) for j in range(len(FUTURE_CASES))]
cax = fig.add_axes([0.905, 0.12, 0.012, 0.22])

top_primary_axes = []
top_eei_axes = []
mid_ts_axes = []
mid_ohc_axes = []
row2_legend_handles = None
case_end_offsets = {}

panel_letters = [f"{chr(97 + i)}." for i in range(3 * len(FUTURE_CASES))]

# Shared color normalization for the bottom-row parametric scatter panels.
cmap = sns.color_palette("viridis", as_cmap=True)
year_bounds = np.arange(1850, 2101, 5)
year_ticks = np.arange(1850, 2101, 25)
norm = mpl.colors.BoundaryNorm(year_bounds, cmap.N, extend="neither")


def _final_value(da):
    """Final annual DataArray, averaged over ensembles when present.

    Keeping this as a DataArray lets depth-dependent offsets broadcast by coordinate.
    """
    if "ens" in da.dims:
        return da.isel(year=-1).mean(dim="ens")
    return da.isel(year=-1)


def _split_ohc_layers(ohc_annual):
    """Split cumulative OHC depth bins into the four layers used in OHC_plots.ipynb."""
    cumulative = {int(d): ohc_annual.sel(ohc_depth=d, drop=True) for d in (-1, 300, 700, 2000)}
    return [
        cumulative[300],
        cumulative[700] - cumulative[300],
        cumulative[2000] - cumulative[700],
        cumulative[-1] - cumulative[2000],
    ]


def _plot_stacked_ohc(ax, ohc_annual, color, ylims):
    """Draw notebook-style stacked OHC layers on `ax`, retaining J17's J m^-2 units."""
    total_da = ohc_annual.sel(ohc_depth=-1, drop=True)
    year = total_da["year"].values
    has_ens = "ens" in total_da.dims
    total_mean = total_da.mean(dim="ens") if has_ens else total_da
    total_vals = np.asarray(total_mean.values, dtype=float)

    # Positive layers stack up from zero and negative layers stack down, as in the notebook.
    up = np.zeros(year.size)
    down = np.zeros(year.size)
    layer_handles = []
    for layer_name, layer_color, layer_da in zip(OHC_LAYERS, LAYER_COLORS, _split_ohc_layers(ohc_annual)):
        vals_da = layer_da.mean(dim="ens") if has_ens else layer_da
        vals = np.nan_to_num(np.asarray(vals_da.values, dtype=float))
        pos = np.clip(vals, 0, None)
        neg = np.clip(vals, None, 0)
        ax.fill_between(year, up, up + pos, color=layer_color, edgecolor="whitesmoke", linewidth=0.4, zorder=1)
        ax.fill_between(year, down, down + neg, color=layer_color, edgecolor="whitesmoke", linewidth=0.4, zorder=1)
        up = up + pos
        down = down + neg
        layer_handles.append(Patch(facecolor=layer_color, label=layer_name))

    ax.plot(year, total_vals, color=TOTAL_OHC_COLOR, lw=2.2, zorder=4)
    # handles = [Line2D([], [], color=TOTAL_OHC_COLOR, lw=2.2, label="Total OHC")]
    handles = []
    if has_ens:
        for stat in ("min", "max"):
            stat_vals = np.asarray(getattr(total_da, stat)(dim="ens").values, dtype=float)
            ax.plot(year, stat_vals, color=MEMBER_RANGE_COLOR, lw=0.8, zorder=3)
        # handles.append(Line2D([], [], color=MEMBER_RANGE_COLOR, lw=0.8, label="Total, member min–max"))

    ax.axhline(0, color="grey", linestyle="--", linewidth=1, zorder=2)
    ax.set_ylim(*ylims)
    ax.tick_params(axis="y", labelcolor=color)
    ax.set_ylabel("OHC change [J m$^{-2}$]", fontsize=FONTSIZE, color=color)

    return handles + layer_handles


def _plot_ts_timeseries(ax, ts_annual, ts_decadal, color):
    """J04-style surface-temperature lines on the left axis of row 2."""
    if "ens" in ts_annual.dims:
        for ens_member in ts_annual["ens"].values:
            ax.plot(ts_annual["year"], ts_annual.sel(ens=ens_member), color=color, lw=0.7, alpha=0.5)
        ts_decadal_mean = ts_decadal.mean(dim="ens")
    else:
        ax.plot(ts_decadal["year"], ts_decadal, color=color, lw=0.7, alpha=0.5)
        ts_decadal_mean = ts_decadal

    ax.plot(
        ts_decadal_mean["year"],
        ts_decadal_mean,
        color=color,
        lw=2.5,
        label="Surface temperature",
    )
    ax.set_ylabel("Surface temperature [K]", fontsize=FONTSIZE, color=color)


for j, case_cfg in enumerate(FUTURE_CASES):
    case_label = case_cfg["case_label"]
    experiment = case_cfg["experiment"]
    xlims = case_cfg["xlims"]
    title = title_dict[case_label][experiment]

    logging.info(f"Preparing data and plotting case: {case_label} / {experiment}")

    # --- Load and normalize one case ----------------------------------------
    asr_ds = data_dict["FSNT"][case_label][experiment]["FSNT"].sel(spatial="G").squeeze().compute()
    olr_ds = data_dict["FLNT"][case_label][experiment]["FLNT"].sel(spatial="G").squeeze().compute()
    ts_ds = data_dict["TS"][case_label][experiment]["TS"].sel(spatial="G").squeeze().compute()

    ohc_ds = ohc_dict[case_label][experiment].squeeze()
    ohc_cumulative = (
        ohc_ds["OHC_global_mean"]
        * ohc_ds.attrs["ocean_area_m2"]
        / EARTH_SA_CAM
    )
    ohc_cumulative = ohc_cumulative - ohc_cumulative.isel(time=0)

    # Preserve J04's OHC continuity across branched cases, for every depth bin.
    preceding_case = case_cfg["preceding_case"]
    if preceding_case is not None:
        ohc_cumulative = ohc_cumulative + case_end_offsets[preceding_case]["ohc_end"]

    # --- Annual and decadal means -------------------------------------------
    asr_annual = weighted_annualmean(asr_ds)
    olr_annual = weighted_annualmean(olr_ds)
    ts_annual = weighted_annualmean(ts_ds)
    eei_annual = asr_annual - olr_annual
    ohc_annual = weighted_annualmean(ohc_cumulative)

    window = 5 #10
    asr_decadal = compute_decadal2(asr_ds, window=window)
    olr_decadal = compute_decadal2(olr_ds, window=window)
    ts_decadal = compute_decadal2(ts_ds, window=window)
    eei_decadal = asr_decadal - olr_decadal

    case_end_offsets[case_label] = {
        "ohc_end": _final_value(ohc_annual),
    }

    n_ens = len(asr_annual["ens"]) if "ens" in asr_annual.dims else 1

    # --- Row 1: ASR, OLR, EEI ------------------------------------------------
    ax1, ax2, _ = plot_eei_timeseries(
        asr_annual,
        olr_annual,
        eei_annual,
        None,
        asr_decadal,
        olr_decadal,
        eei_decadal,
        None,
        ax=axes_top[j],
        fontsize=FONTSIZE,
        case_name=title,
        colors=colors,
    )
    top_primary_axes.append(ax1)
    top_eei_axes.append(ax2)

    ax1.set_title(title, fontsize=FONTSIZE + 2, fontweight="bold")
    ax1.set_xlim(*xlims)
    ax2.set_xlim(*xlims)
    ax1.set_ylim(*SHARED_LIMITS["ax1_lims"])
    ax2.set_ylim(*SHARED_LIMITS["ax2_lims"])
    ax2.axhline(0, color="black", linestyle="--", linewidth=1)
    ax1.set_facecolor("whitesmoke")
    ax1.text(
        0.98,
        0.98,
        f"N={n_ens}",
        fontsize=FONTSIZE,
        fontweight="bold",
        transform=ax1.transAxes,
        verticalalignment="top",
        horizontalalignment="right",
    )
    ax1.text(
        0.02,
        0.98,
        panel_letters[j],
        fontsize=FONTSIZE,
        fontweight="bold",
        transform=ax1.transAxes,
        verticalalignment="top",
    )

    # --- Row 2: stacked OHC layers and surface temperature ------------------
    axb = axes_mid[j]
    axb2 = axb.twinx()
    mid_ts_axes.append(axb)
    mid_ohc_axes.append(axb2)

    ts_color = colors[4]
    ohc_color = "black" # colors[0]

    axb.grid(True, alpha=0.3)
    _plot_ts_timeseries(axb, ts_annual, ts_decadal, ts_color)
    stacked_ohc_handles = _plot_stacked_ohc(
        axb2,
        ohc_annual,
        ohc_color,
        SHARED_LIMITS["axb2_lims"],
    )
    if j == 0:
        row2_legend_handles = stacked_ohc_handles

    axb.set_xlim(*xlims)
    axb2.set_xlim(*xlims)
    axb.set_ylim(*SHARED_LIMITS["axb1_lims"])
    axb2.set_ylim(*SHARED_LIMITS["axb2_lims"])
    axb.set_facecolor("whitesmoke")
    axb.text(
        0.02,
        0.98,
        panel_letters[len(FUTURE_CASES) + j],
        fontsize=FONTSIZE,
        fontweight="bold",
        transform=axb.transAxes,
        verticalalignment="top",
    )
    axb.set_xlabel("")

    # --- Row 3: OLR/ASR parametric panels -----------------------------------
    asr_decadal_scatter = asr_decadal.isel(year=slice(5, None, 10))
    olr_decadal_scatter = olr_decadal.isel(year=slice(5, None, 10))
    if "ens" in asr_decadal_scatter.dims:
        asr_decadal_scatter = asr_decadal_scatter.mean(dim="ens")
        olr_decadal_scatter = olr_decadal_scatter.mean(dim="ens")

    plot_radiative_imbalance_annual(
        olr_annual,
        asr_annual,
        ax=axes_bottom[j],
        cax=cax,
        add_colorbar=False,
        plot_kwargs={"s": 5, "alpha": 0.5},
        connected=False,
        line11=False,
        norm=norm,
    )
    decadal_out = plot_radiative_imbalance_annual(
        olr_decadal_scatter,
        asr_decadal_scatter,
        ax=axes_bottom[j],
        cax=cax,
        add_colorbar=(j == 0),
        plot_kwargs={"s": 50, "facecolors": "none", "edgecolors": "black"},
        connected=False,
        line11=False,
        norm=norm,
    )
    if j == 0:
        cbar = decadal_out[-1]

    ax = axes_bottom[j]
    ax.set_xlim(*SHARED_LIMITS["scatter_lims"])
    ax.set_ylim(*SHARED_LIMITS["scatter_lims"])
    min_val, max_val = SHARED_LIMITS["scatter_lims"]
    ax.plot([min_val, max_val], [min_val, max_val], color="grey", linestyle="--", zorder=0)
    add_colorfill(ax, (min_val, max_val))
    ax.set_facecolor("whitesmoke")
    ax.text(
        235.2,
        244.2,
        panel_letters[2 * len(FUTURE_CASES) + j],
        fontsize=FONTSIZE,
        fontweight="bold",
    )

# %%

# Legend handles from the first column.
top_handles, _ = top_primary_axes[0].get_legend_handles_labels()
top_eei_handles, _ = top_eei_axes[0].get_legend_handles_labels()
# top_primary_axes[0].legend(
#     top_handles[:2] + top_eei_handles[:1],
#     ["ASR", "OLR", "EEI"],
#     loc=(0.09, 0.7),
#     fontsize=FONTSIZE - 3,
#     framealpha=0.9,
# )

mid_ts_handles, mid_ts_labels = mid_ts_axes[0].get_legend_handles_labels()
# mid_handles = mid_ts_handles[:1] + list(row2_legend_handles or [])
# mid_labels = mid_ts_labels[:1] + [handle.get_label() for handle in (row2_legend_handles or [])]
mid_handles = list(row2_legend_handles or [])
mid_labels = [handle.get_label() for handle in (row2_legend_handles or [])]
mid_ts_axes[0].legend(
    mid_handles,
    mid_labels,
    loc=(0.09, 0.63),
    ncol=1,
    fontsize=FONTSIZE - 5,
    framealpha=0.9,
)

# Shared colorbar for the bottom row.
cbar.set_ticks(year_ticks)
cbar.set_label("Year")

# Add the energy-gain/loss arrows to the first parametric panel.
add_arrow(axes_bottom[0], 242, 1, fontsize=10)

# Label cleanup: only outer-column y labels and bottom-row x labels.
for j in range(len(FUTURE_CASES)):
    ax1 = top_primary_axes[j]
    ax2 = top_eei_axes[j]
    axb = mid_ts_axes[j]
    axb2 = mid_ohc_axes[j]

    ax1.set_xlabel("")
    axb.set_xlabel("")

    if j > 0:
        remove_axis_text_objects(ax1, ["ASR", "OLR"])
        ax1.set_ylabel("")
        ax1.set_yticklabels([])
        axb.set_ylabel("")
        axb.set_yticklabels([])
        axes_bottom[j].set_ylabel("")
        axes_bottom[j].set_yticklabels([])
    else:
        ax1.tick_params(axis="y", labelcolor=colors[1])
        axb.tick_params(axis="y", labelcolor=colors[4])

    if j < len(FUTURE_CASES) - 1:
        ax2.set_ylabel("")
        ax2.set_yticklabels([])
        axb2.set_ylabel("")
        axb2.set_yticklabels([])
    else:
        ax2.tick_params(axis="y", labelcolor=colors[2])
        axb2.tick_params(axis="y", labelcolor=ohc_color)

# %%

out_path = Path(__file__).parent.parent / "figures" / "figure_CESMsummary_with_timeseries.png"
fig.savefig(out_path, dpi=300, bbox_inches="tight")
logging.info("Saved %s", out_path)
plt.close(fig)

# %%
