# %% Cell 1: find one downloaded file
from astropy.io import fits

from transitlens.data import mast

files = mast.local_files(100100827)
path = files[0]
print(path.name)
print(f"{len(files)} files available")
# %%
# %% Cell 2: open it and list its HDUs
hdul = fits.open(path)
hdul.info()
# %%

# %% Cell 3: the primary header (metadata about the star and observation)
primary = hdul[0].header
for key in ["OBJECT", "TICID", "SECTOR", "CAMERA", "CCD",
            "TESSMAG", "TEFF", "LOGG", "RADIUS", "RA_OBJ", "DEC_OBJ"]:
    print(f"{key:8s} {primary.get(key)}")# %% Cell 3: the primary header (metadata about the star and observation)
primary = hdul[0].header

# %%

# %% Cell 4: the light-curve table's columns
lightcurve = hdul[1]
print(lightcurve.columns.names)
print(len(lightcurve.data), "rows (one per 2-minute cadence)")
# %%

# %% Cell 5: the time reference system, from the light-curve header
lc_header = hdul[1].header
for key in ["TIMESYS", "TIMEREF", "TIMEUNIT", "BJDREFI", "BJDREFF",
            "TSTART", "TSTOP", "TIMEDEL", "EXPOSURE", "INT_TIME", "NUM_FRM"]:
    print(f"{key:9s} {lc_header.get(key)}")
# %%

# %% Cell 6: the TIME column
import numpy as np

data = hdul[1].data
time = data["TIME"]
print("dtype:", time.dtype)
print("NaN count:", np.isnan(time).sum(), "of", len(time))
print("first / last valid time:", np.nanmin(time), np.nanmax(time))
print("span (days):", np.nanmax(time) - np.nanmin(time))
# %%
# %% Cell 7: cadence spacing and gaps
valid = time[~np.isnan(time)]
spacing = np.diff(valid)
print("median spacing (minutes):", np.median(spacing) * 24 * 60)
for i in np.where(spacing > 0.1)[0]:
    print(f"gap of {spacing[i]:.2f} d between BTJD {valid[i]:.3f} and {valid[i + 1]:.3f}")
# %%
# %% Cell 8: flux columns: units and basic statistics
for name in ["SAP_FLUX", "PDCSAP_FLUX", "SAP_BKG"]:
    col = data[name]
    unit = hdul[1].columns[name].unit
    print(f"{name:12s} unit={unit}  NaN={np.isnan(col).sum():5d}  "
          f"median={np.nanmedian(col):10.1f}  min={np.nanmin(col):10.1f}  "
          f"max={np.nanmax(col):10.1f}")
# %%
# %% Cell 9: are the NaNs in the same cadences?
no_time = np.isnan(data["TIME"])
no_sap = np.isnan(data["SAP_FLUX"])
no_pdc = np.isnan(data["PDCSAP_FLUX"])
print("no time          :", no_time.sum())
print("no SAP flux      :", no_sap.sum())
print("no PDCSAP flux   :", no_pdc.sum())
print("no time AND no SAP:", (no_time & no_sap).sum())
print("no PDCSAP but has SAP:", (no_pdc & ~no_sap).sum())

rows = np.where(no_time)[0]
print("NaN-time rows run from index", rows.min(), "to", rows.max(),
      "| one contiguous block:", rows.max() - rows.min() + 1 == len(rows))
# %%
# %% Cell 10: look at it (nothing masked or removed)
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
axes[0].plot(data["TIME"], data["SAP_FLUX"], ".", ms=1)
axes[0].set_ylabel("SAP_FLUX (e-/s)")
axes[1].plot(data["TIME"], data["PDCSAP_FLUX"], ".", ms=1)
axes[1].set_ylabel("PDCSAP_FLUX (e-/s)")
axes[1].set_xlabel("Time (BTJD)")
fig.suptitle("TIC 100100827, sector 2: raw columns, no quality mask applied")
plt.show()
# %%
# %% Cell 11: PDC corrections, which should explain the ~4% SAP -> PDCSAP offset
for key in ["CROWDSAP", "FLFRCSAP", "PDCVAR", "PDCMETHD", "NUMBAND"]:
    print(f"{key:9s} {lc_header.get(key)}")

ratio = np.nanmedian(data["PDCSAP_FLUX"]) / np.nanmedian(data["SAP_FLUX"])
crowd, frac = lc_header.get("CROWDSAP"), lc_header.get("FLFRCSAP")
print(f"median PDCSAP / median SAP = {ratio:.4f}")
if crowd and frac:
    print(f"CROWDSAP / FLFRCSAP        = {crowd / frac:.4f}  (should be close)")
# %%
# %% Cell 12: which QUALITY flags are set in this file?
from lightkurve.utils import TessQualityFlags

quality = data["QUALITY"].astype(np.int64)  # FITS data is big-endian; convert once
print("lightkurve default bitmask:", TessQualityFlags.DEFAULT_BITMASK)
print("cadences with QUALITY == 0:", (quality == 0).sum(), "of", len(quality), "\n")

for bit in range(16):
    flag = 1 << bit
    n = int(((quality & flag) > 0).sum())
    if n:
        name = TessQualityFlags.STRINGS.get(flag, "?")
        masked = bool(flag & TessQualityFlags.DEFAULT_BITMASK)
        print(f"value {flag:6d}  {n:6d} cadences  masked by default: {str(masked):5s}  {name}")
# %%
# %% Cell 13: how much does the default mask really cost us?
mask = (quality & TessQualityFlags.DEFAULT_BITMASK) > 0
usable = ~no_pdc
print("flagged by default mask          :", mask.sum())
print("flagged AND time is NaN          :", (mask & no_time).sum())
print("cadences with valid PDCSAP       :", usable.sum())
print("  of those, flagged by the mask  :", (usable & mask).sum())
print("flagged but PDCSAP is valid, as % of valid:",
      f"{100 * (usable & mask).sum() / usable.sum():.1f}%")
print("NOT flagged but PDCSAP is NaN    :", (~mask & no_pdc).sum())
# %%
# %% Cell 14: where are the 321 cadences that have SAP but no PDCSAP?
def runs(flags):
    """(start, end) row indices of each contiguous run of True."""
    edges = np.diff(np.concatenate(([0], flags.astype(int), [0])))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0] - 1))

found = runs(no_pdc & ~no_sap)
print(len(found), "contiguous runs")
for start, end in found[:15]:
    print(f"rows {start}-{end} ({end - start + 1} cadences)  "
          f"BTJD {data['TIME'][start]:.3f} to {data['TIME'][end]:.3f}")
# %%
# %% Cell 15: what is inside the 17087 mask, and the EXPOSURE check
print("Flags inside the default mask:")
for bit in range(16):
    flag = 1 << bit
    if flag & TessQualityFlags.DEFAULT_BITMASK:
        print(f"  {flag:6d}  {TessQualityFlags.STRINGS.get(flag, '?')}")

telapse = lc_header["TSTOP"] - lc_header["TSTART"]
deadc = lc_header.get("DEADC")
print("\nTSTOP - TSTART =", telapse, "d | DEADC =", deadc, "| EXPOSURE =", lc_header["EXPOSURE"])
if deadc:
    print("TSTOP-TSTART times DEADC =", telapse * deadc)
# %%
# %% Cell 16: the 400 flagged cadences that still have a timestamp
timed_flagged = (quality > 0) & ~no_time
print("flagged, with a valid time:", timed_flagged.sum())

values, counts = np.unique(quality[timed_flagged], return_counts=True)
print("QUALITY values (and how many cadences each):", dict(zip(values.tolist(), counts.tolist())))

# Are the stray low points in the SAP plot flagged?
sap = data["SAP_FLUX"].astype(float)
lowest = np.argsort(np.where(np.isnan(sap), np.inf, sap))[:12]
print("\n12 lowest SAP_FLUX values:")
for i in lowest:
    print(f"  row {i:5d}  BTJD {time[i]:.3f}  SAP {sap[i]:8.1f}  QUALITY {quality[i]}")
# %%
# %% Cell 17: the same accounting for all 10 sectors
import pandas as pd

rows = []
for p in files:
    with fits.open(p) as h:
        d = h[1].data
        q = d["QUALITY"].astype(np.int64)
        pdc_nan = np.isnan(d["PDCSAP_FLUX"])
        masked = (q & TessQualityFlags.DEFAULT_BITMASK) > 0
        rows.append({
            "sector": h[0].header["SECTOR"],
            "n": len(q),
            "flagged %": round(100 * masked.mean(), 1),
            "PDCSAP NaN %": round(100 * pdc_nan.mean(), 1),
            "flagged & PDCSAP valid": int((masked & ~pdc_nan).sum()),
            "unflagged & PDCSAP NaN": int((~masked & pdc_nan).sum()),
            "bits present": [1 << b for b in range(16) if ((q >> b) & 1).any()],
        })
print(pd.DataFrame(rows).to_string(index=False))
# %%
# %% Cell 18: three tests of the hypotheses above
DEFAULT = TessQualityFlags.DEFAULT_BITMASK

by_sector = {}
for p in files:
    with fits.open(p) as h:
        d = h[1].data
        by_sector[h[0].header["SECTOR"]] = {
            "q": d["QUALITY"].astype(np.int64),
            "pdc_nan": np.isnan(d["PDCSAP_FLUX"]),
            "t_nan": np.isnan(d["TIME"]),
        }


def bit_counts(q, select):
    return {1 << b: int(((q[select] >> b) & 1).sum())
            for b in range(16) if ((q[select] >> b) & 1).any()}


# Test 1: names of every bit present in any of the 10 sectors
present = set()
for s in by_sector.values():
    present |= set(bit_counts(s["q"], np.ones(len(s["q"]), dtype=bool)))
print("Bits present in the 10 files:")
for flag in sorted(present):
    print(f"  {flag:6d}  in default mask: {str(bool(flag & DEFAULT)):5s}  "
          f"{TessQualityFlags.STRINGS.get(flag, '?')}")

# Test 2: which bits sit on cadences the mask misses / the mask removes alone
print("\nNOT masked by default, but PDCSAP is NaN:")
for sector, s in by_sector.items():
    sel = ((s["q"] & DEFAULT) == 0) & s["pdc_nan"]
    print(f"  sector {sector:3d}: {sel.sum():5d} cadences, bits {bit_counts(s['q'], sel)}")

print("\nMasked by default, but PDCSAP is valid:")
for sector, s in by_sector.items():
    sel = ((s["q"] & DEFAULT) > 0) & ~s["pdc_nan"]
    if sel.any():
        print(f"  sector {sector:3d}: {sel.sum():5d} cadences, bits {bit_counts(s['q'], sel)}")

# Test 3: do we reproduce lightkurve's two warnings?
print("\nLightkurve warned: 5871/19412 and 4108/18307")
for sector in (3, 106):
    s = by_sector[sector]
    valid_time = ~s["t_nan"]
    flagged = (s["q"] & DEFAULT) > 0
    print(f"  sector {sector:3d}: valid-time cadences {valid_time.sum()}, "
          f"flagged among them {(flagged & valid_time).sum()}")
# %%
# %% Cell 19: the APERTURE HDU, which pixels made the light curve
aperture = hdul[2].data
ap_header = hdul[2].header
print("shape:", aperture.shape)
print("distinct values:", np.unique(aperture))
in_aperture = (aperture & 2) > 0   # bit value 2 = pixel in optimal photometric aperture
print("pixels in optimal aperture:", in_aperture.sum(), "| header NPIXSAP:", ap_header.get("NPIXSAP"))

fig, ax = plt.subplots(figsize=(4, 4))
ax.imshow(aperture, origin="lower")
ys, xs = np.where(in_aperture)
ax.plot(xs, ys, "rs", mfc="none", ms=12)
ax.set_title("APERTURE image; red squares = optimal aperture")
plt.show()
# %%
# %% Cell 20: diagnostic time series, with quality-flagged cadences removed (plot only)
good = (quality == 0) & ~no_time
dumps = time[(quality & 32) > 0]       # momentum dumps (Desaturation events)
dumps = dumps[~np.isnan(dumps)]

panels = ["SAP_BKG", "MOM_CENTR1", "MOM_CENTR2", "POS_CORR1", "POS_CORR2"]
fig, axes = plt.subplots(len(panels), 1, figsize=(12, 9), sharex=True)
for ax, name in zip(axes, panels):
    ax.plot(time[good], data[name][good], ".", ms=1)
    ax.set_ylabel(name)
    for d in dumps:
        ax.axvline(d, color="r", alpha=0.3, lw=0.5)
axes[-1].set_xlabel("Time (BTJD)")
fig.suptitle("Diagnostics (red lines = momentum dumps)")
plt.show()
# %%
# %% Cell 21: the 19 unexplained NaN-PDCSAP cadences in sector 69
s69 = next(p for p in files if "-s0069-" in p.name)
with fits.open(s69) as h:
    d = h[1].data
    q69 = d["QUALITY"].astype(np.int64)
    odd = (np.isnan(d["PDCSAP_FLUX"]) & ((q69 & (17087 | 4096 | 8192 | 32768)) == 0))
    print("cadences:", odd.sum())
    print("QUALITY values:", np.unique(q69[odd]))
    print("TIME is NaN in:", int(np.isnan(d["TIME"][odd]).sum()), "of them")
    print("SAP_FLUX NaN in:", int(np.isnan(d["SAP_FLUX"][odd]).sum()), "of them")
    idx = np.where(odd)[0]
    print("row indices:", idx[:5], "...", idx[-5:])
# %%
