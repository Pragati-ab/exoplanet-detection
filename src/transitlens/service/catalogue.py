"""The TESS Objects of Interest catalogue, for browsing and looking up stars.

The catalogue is the NASA Exoplanet Archive TOI table already in data/external. It gives the
Explore and Search pages real targets. Nothing here comes from the model: the planet-likeness
score only exists once a star has been analysed.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

CATEGORIES = {
    "known": ("CP", "KP"),  # confirmed or known planets
    "candidates": ("PC", "APC"),  # planet candidates
    "false-positives": ("FP", "FA"),  # rejected by follow-up
}
COLUMNS = {"tic": "tid", "toi": "toi", "disposition": "tfopwg_disp", "period_d": "pl_orbper",
           "depth_ppm": "pl_trandep", "duration_h": "pl_trandurh", "tmag": "st_tmag",
           "teff": "st_teff", "rad": "st_rad"}
# Named lists on the Explore page, defined only from catalogue columns (never from the model).
COLLECTIONS = {
    "faint": ("Faint stars (Tmag > 12)", lambda t: t["st_tmag"] > 12),
    "long": ("Long periods (> 20 d)", lambda t: t["pl_orbper"] > 20),
    "shallow": ("Shallow transits (< 500 ppm)", lambda t: t["pl_trandep"] < 500),
    "rejected": ("Rejected by follow-up (FP / FA)", lambda t: t["tfopwg_disp"].isin(("FP", "FA"))),
}
REQUIRED = ("tid", "toi", "tfopwg_disp")


def _clean(value, digits: int | None = None):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    if pd.isna(value):
        return None
    return round(float(value), digits) if digits is not None else value


class Catalogue:
    def __init__(self, table: pd.DataFrame, trained_tics: set[int] | None = None,
                 snapshot: str | None = None) -> None:
        missing = [c for c in REQUIRED if c not in table.columns]
        if missing:
            raise ValueError(f"The TOI table lacks the columns {missing}.")
        table = table.copy()
        table["tid"] = pd.to_numeric(table["tid"], errors="coerce")
        table["toi"] = pd.to_numeric(table["toi"], errors="coerce")
        table = table.dropna(subset=["tid", "toi"])
        table["tid"] = table["tid"].astype("int64")
        table["tfopwg_disp"] = table["tfopwg_disp"].astype(str).str.strip().str.upper()
        sort = ["st_tmag", "toi"] if "st_tmag" in table else ["toi"]
        self.table = table.sort_values(sort, na_position="last").reset_index(drop=True)
        self.trained = trained_tics or set()
        self.snapshot = snapshot

    @classmethod
    def from_directories(cls, external: Path, processed: Path) -> Catalogue | None:
        """The newest data/external/toi_*.csv and the stars the model was trained on, or None."""
        for path in sorted(Path(external).glob("toi_*.csv"), reverse=True):
            table = pd.read_csv(path)
            if all(c in table.columns for c in REQUIRED):
                trained = set()
                features = Path(processed) / "blind_features.csv"
                if features.is_file():
                    blind = pd.read_csv(features, usecols=["tid", "recovered", "usable"])
                    ok = blind["recovered"].eq(True) & blind["usable"].eq(True)
                    trained = set(blind.loc[ok, "tid"].astype("int64"))
                return cls(table, trained, path.name)
        return None

    def summary(self) -> dict:
        counts = self.table["tfopwg_disp"].value_counts()
        out = {name: int(sum(counts.get(code, 0) for code in codes))
               for name, codes in CATEGORIES.items()}
        return {"total": len(self.table), "snapshot": self.snapshot, **out,
                "trained_stars": len(self.trained), "collections": self.collections()}

    def _match(self, text: str) -> pd.Series:
        lowered = text.strip().lower()
        explicit_tic = "tic" in lowered
        q = lowered.replace("toi", "").replace("tic", "").replace("-", "").replace(" ", "")
        if not q:
            return pd.Series(True, index=self.table.index)
        if "." in q:
            return self.table["toi"].map(lambda v: f"{v:.2f}").str.startswith(q)
        if q.isdigit() and (explicit_tic or len(q) >= 5):
            return self.table["tid"].astype(str).str.startswith(q)
        if q.isdigit():
            return self.table["toi"].astype(int) == int(q)
        return pd.Series(False, index=self.table.index)

    def collections(self) -> list[dict]:
        """The named lists that can be built from the columns this table has."""
        out = []
        for key, (label, rule) in COLLECTIONS.items():
            try:
                count = int(rule(self.table).sum())
            except KeyError:
                continue
            out.append({"id": key, "label": label, "count": count})
        return out

    def search(self, category: str | None = None, q: str = "", limit: int = 60,
               offset: int = 0, collection: str | None = None) -> dict:
        if category is not None and category not in CATEGORIES:
            raise ValueError(f"Unknown category {category!r}.")
        if collection is not None and collection not in COLLECTIONS:
            raise ValueError(f"Unknown collection {collection!r}.")
        mask = self._match(q)
        if category:
            mask &= self.table["tfopwg_disp"].isin(CATEGORIES[category])
        if collection:
            try:
                mask &= COLLECTIONS[collection][1](self.table)
            except KeyError:
                raise ValueError(f"The TOI table has no column for {collection!r}.") from None
        rows = self.table[mask]
        page = rows.iloc[max(offset, 0): max(offset, 0) + max(min(limit, 200), 1)]
        items = []
        for record in page.to_dict("records"):
            item = {key: _clean(record.get(col)) for key, col in COLUMNS.items()}
            item["tic"] = int(record["tid"])
            item["toi"] = f"{record['toi']:.2f}"
            item["disposition"] = record["tfopwg_disp"]
            for key, digits in (("period_d", 4), ("depth_ppm", 0), ("duration_h", 2),
                                ("tmag", 2), ("teff", 0), ("rad", 2)):
                item[key] = _clean(record.get(COLUMNS[key]), digits)
            item["in_training"] = int(record["tid"]) in self.trained
            items.append(item)
        return {"total": len(rows), "offset": max(offset, 0), "items": items}
