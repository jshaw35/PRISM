"""Period-mean ocean heat content (OHC) in latitude bands, for the anomalies in zonal_means.ipynb.

Usage:
    python zonal_ohc_periods.py [--periods SSP2-4.5:2050:2069 ...] [--out PATH] [--workers N]

For every period (condition, first year, last year) and every member that ohc_cases.load_experiments keeps for that
condition's experiment (duplicates dropped), the month-length-weighted mean OHC over the period, integrated over the
ocean cells of each 5-degree latitude band, by depth bin [J]. Banding is ohc_cases.latitude_band_sums: native POP
grid, every ocean cell binned by its T-point latitude, no regridding. Each member's bands are checked to sum, in
every depth bin, to its OHC_global_mean * ocean_area_m2 over the same months.

The notebook forms anomalies from these: a condition's period minus the ensemble mean of a baseline period (by
default SSP2-4.5 2015-2034; CMIP6-historical-WACCM 1995-2014 as the alternate -- the historical runs end in
December 2014, so they can't supply 2015-2034).

Output dims (period, member, ohc_depth, lat). A period with fewer members than others (Historical has 3) is NaN for
the missing ones. OHC_global_total holds the same period means from OHC_global_mean, for checking.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import xarray as xr

import ohc_cases as oc

EXPERIMENTS = {  # condition name as in zonal_means.ipynb: (family, short experiment label)
    "SSP2-4.5": ("CESM2_WACCM_SSP2-4.5", "CMIP6-SSP2-4.5-WACCM"),
    "ARISE-1.5": ("ARISE_SAI", "SSP245-TSMLT-GAUSS-DEFAULT"),
    "ARISE-1.0": ("ARISE-1.0", "SSP245-TSMLT-GAUSS-LOWER-0.5"),
    "Historical": ("CESM2_WACCM_HIST", "CMIP6-historical-WACCM"),
}
DEFAULT_PERIODS = [
    "SSP2-4.5:2050:2069", "ARISE-1.5:2050:2069", "ARISE-1.0:2050:2069",  # the conditions
    "SSP2-4.5:2015:2034",                                                # default baseline
    "Historical:1995:2014",                                              # alternate baseline
]
DEFAULT_OUT = "/glade/work/wkamp/GEO/PRISM/PRISM/OHC_levels/data/zonal_ohc_periods.nc"
RTOL = 1e-5  # bands must sum to the global total within this


def parse_period(text):
    condition, first, last = text.split(":")
    if condition not in EXPERIMENTS:
        raise ValueError(f"unknown condition {condition!r}; choose from {list(EXPERIMENTS)}")
    first, last = int(first), int(last)
    if last < first:
        raise ValueError(f"{text}: last year before first")
    return condition, first, last


def process(job):
    """Band totals (ohc_depth, lat) [J] and global totals (ohc_depth,) [J] of one member's period-mean OHC."""
    import dask
    dask.config.set(scheduler="synchronous")  # one process per member already; no nested thread pools
    period, member, case, files, first, last = job
    area_m2 = oc.ocean_cell_area_m2()
    years = list(range(first, last + 1))
    ds = xr.open_mfdataset(sorted(files), combine="by_coords", data_vars="minimal", coords="minimal",
                           compat="override", use_cftime=True, chunks={"time": 12})
    oc._check_monthly_axis(case, ds["time"])
    ocean = area_m2.notnull().values  # compared over ocean only: the ARISE-1.0 files leave TLAT NaN over some land
    if not np.allclose(ds["TLAT"].values[ocean], area_m2["TLAT"].values[ocean]):
        raise ValueError(f"{case}: OHC grid differs from the ancillary grid")
    mean = oc._window_mean(ds["OHC"], years, case).load()
    glob = (oc._window_mean(ds["OHC_global_mean"], years, case) * ds.attrs["ocean_area_m2"]).load()
    ds.close()
    bands = oc.latitude_band_sums(mean, area_m2, oc.LAT_EDGES_5).transpose("ohc_depth", "lat")
    glob = glob.sel(ohc_depth=bands["ohc_depth"])
    mismatch = float(np.max(np.abs(bands.sum("lat") - glob) / np.abs(glob)))
    if mismatch > RTOL:
        raise ValueError(f"{case} {first}-{last}: bands sum to the global total only within {mismatch:.1e}")
    print(f"  {period} {member}: global OHC {float(glob.sel(ohc_depth=-1)) / oc.ZJ:.1f} ZJ, "
          f"band-sum mismatch {mismatch:.1e}", flush=True)
    return period, member, bands.values, glob.values, bands["ohc_depth"].values, mismatch


def main(periods, out_path, workers):
    conditions = sorted({c for c, _, _ in periods})
    cases = oc.discover_cases()
    labels = cases.experiment.map(oc.experiment_label)
    wanted = {EXPERIMENTS[c] for c in conditions}
    cases = cases[[(f, l) in wanted for f, l in zip(cases.family, labels)]]
    experiments = oc.load_experiments(cases, depth=-1)  # only to get the members it keeps (duplicates dropped)

    jobs, members_of = [], {}
    for condition, first, last in periods:
        family, label = EXPERIMENTS[condition]
        key = oc.find_experiment(experiments, family, label)
        members = list(experiments[key]["member"].values)
        rows = cases[(cases.family == family) & (cases.experiment == key[1]) & cases.member.isin(members)]
        name = f"{condition} {first}-{last}"
        members_of[name] = members
        jobs += [(name, row.member, row.case, row.files, first, last) for row in rows.itertuples()]
    print(f"Processing {len(jobs)} member-periods with {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(process, jobs))

    names = [f"{c} {a}-{b}" for c, a, b in periods]
    members = sorted({m for ms in members_of.values() for m in ms})
    depth = results[0][4]
    n_lat = results[0][2].shape[-1]
    bands = np.full((len(names), len(members), depth.size, n_lat), np.nan)
    glob = np.full((len(names), len(members), depth.size), np.nan)
    worst = 0.0
    for name, member, b, g, d, mismatch in results:
        if not np.array_equal(d, depth):
            raise ValueError(f"{name} {member}: depth bins differ from the other cases")
        bands[names.index(name), members.index(member)] = b
        glob[names.index(name), members.index(member)] = g
        worst = max(worst, mismatch)
    for name in names:
        got = ~np.isnan(bands[names.index(name)]).all(axis=(1, 2))
        if sorted(np.array(members)[got]) != sorted(members_of[name]):
            raise ValueError(f"{name}: missing members")

    edges = np.asarray(oc.LAT_EDGES_5, dtype=float)
    area_m2 = oc.ocean_cell_area_m2()
    ocean_area = oc.latitude_band_sums(xr.ones_like(area_m2), area_m2, edges).values
    ds = xr.Dataset(
        {
            "OHC_band_total": (("period", "member", "ohc_depth", "lat"), bands, dict(
                units="J", long_name="Period-mean ocean heat content in the latitude band (ocean cells only)")),
            "OHC_global_total": (("period", "member", "ohc_depth"), glob, dict(
                units="J", long_name="Period-mean global ocean heat content, OHC_global_mean * ocean_area_m2")),
        },
        coords={
            "period": names,
            "condition": ("period", [c for c, _, _ in periods]),
            "first_year": ("period", [a for _, a, _ in periods]),
            "last_year": ("period", [b for _, _, b in periods]),
            "member": members, "ohc_depth": depth, "lat": 0.5 * (edges[:-1] + edges[1:]),
            "lat_bnds": (("lat", "bnds"), np.stack([edges[:-1], edges[1:]], axis=-1)),
            "ocean_area_m2": ("lat", ocean_area, dict(units="m2", long_name="Ocean area of the latitude band")),
        },
        attrs=dict(
            title="Period-mean OHC in latitude bands (POP grid, cells binned by T-point latitude)",
            cases="; ".join(f"{c}: {EXPERIMENTS[c][0]}/{EXPERIMENTS[c][1]}" for c in conditions),
            lat_edges=edges, ohc_depth_note="-1 = full column; 300, 700, 2000 = 0 to that depth [m]",
            max_relative_mismatch=worst, created_by=os.path.abspath(__file__),
        ),
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = f"{out_path}.tmp{os.getpid()}"  # write then rename, so an open notebook never sees a half-written file
    ds.to_netcdf(tmp_path)
    os.replace(tmp_path, out_path)
    print(f"Wrote {out_path} (worst band-sum mismatch {worst:.1e})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--periods", nargs="+", default=DEFAULT_PERIODS, help="CONDITION:FIRST:LAST, inclusive")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("NCPUS", 1)))
    args = parser.parse_args()
    main([parse_period(p) for p in args.periods], args.out, args.workers)
