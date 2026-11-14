"""Resolve user input (TIC ID, TOI number or star name) to a TIC ID."""
from __future__ import annotations

import re
from dataclasses import dataclass

import astropy.units as u
import pandas as pd
from astroquery.mast import Catalogs

from transitlens.data import toi as toi_catalogue

_TIC_RE = re.compile(r"^\s*TIC[\s_-]*(\d+)\s*$", re.IGNORECASE)
_TOI_RE = re.compile(r"^\s*TOI[\s_-]*(\d+)(?:\.\d+)?\s*$", re.IGNORECASE)

TIC_COLUMNS = ["ID", "ra", "dec", "Tmag", "Teff", "logg", "rad", "mass", "rho"]


@dataclass(frozen=True)
class Target:
    tic_id: int
    query: str
    method: str  # "tic", "toi" or "name"
    note: str = ""


def parse_identifier(text: str) -> tuple[str, str]:
    """Classify input. Returns (kind, value). Bare numbers are ambiguous and rejected."""
    cleaned = text.strip()
    if cleaned.isdigit():
        raise ValueError(f"'{cleaned}' is ambiguous: write 'TIC {cleaned}' or 'TOI-{cleaned}'.")
    if match := _TIC_RE.match(cleaned):
        return "tic", match.group(1)
    if match := _TOI_RE.match(cleaned):
        return "toi", match.group(1)  # star number; the .NN candidate suffix is dropped
    return "name", cleaned


def _resolve_name(name: str, radius_arcsec: float = 10.0) -> Target:
    table = Catalogs.query_object(name, radius=radius_arcsec * u.arcsec, catalog="TIC")
    if len(table) == 0:
        raise LookupError(f"No TIC object within {radius_arcsec} arcsec of '{name}'.")
    df = table.to_pandas()
    df["Tmag"] = pd.to_numeric(df["Tmag"], errors="coerce")
    stars = df[df["objType"] == "STAR"] if "objType" in df.columns else df
    if stars.empty:
        stars = df
    best = stars.sort_values("Tmag").iloc[0]
    note = (
        f"{len(stars)} TIC star(s) within {radius_arcsec:.0f} arcsec; "
        f"chose the brightest (TIC {best['ID']}, Tmag={best['Tmag']:.2f}). Verify this."
    )
    return Target(int(best["ID"]), name, "name", note)


def resolve_target(text: str, toi_df: pd.DataFrame | None = None) -> Target:
    kind, value = parse_identifier(text)
    if kind == "tic":
        return Target(int(value), text, "tic")
    if kind == "toi":
        if toi_df is None:
            toi_df = toi_catalogue.load_toi_catalogue()
        return Target(toi_catalogue.tic_for_toi(toi_df, value), text, "toi")
    return _resolve_name(value)


def _to_python(value: object) -> object:
    if value is None or pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def fetch_tic_params(tic_id: int) -> dict:
    """Stellar parameters from the TIC (Teff, radius, mass, density, ...) for Stage 8."""
    table = Catalogs.query_criteria(catalog="Tic", ID=int(tic_id))
    if len(table) == 0:
        raise LookupError(f"TIC {tic_id} not found.")
    row = table.to_pandas().iloc[0]
    return {c: _to_python(row[c]) if c in row.index else None for c in TIC_COLUMNS}