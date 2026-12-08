"""DataCleaner: chainable cleaning steps, each written to a log for the EDA report.
Numeric gaps in ML features are kept as NaN on purpose: Module 2 imputes them inside the
Pipeline (fitted on the training split only) so the model stays leakage-free."""
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype

WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}


class DataCleaner:
    def __init__(self, df, name):
        self.df = df.copy()
        self.name = name
        self.log = []

    def _note(self, msg):
        self.log.append(f"{self.name}: {msg}")

    def drop_duplicates(self, subset=None):
        before = len(self.df)
        self.df = self.df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
        self._note(f"removed {before - len(self.df)} duplicate rows")
        return self

    def parse_dates(self, col, formats):
        if is_datetime64_any_dtype(self.df[col]):
            self._note(f"{col} already datetime")
            return self
        raw = self.df[col].astype("string").str.strip()
        out = pd.to_datetime(raw, format=formats[0], errors="coerce")
        for fmt in formats[1:]:
            out = out.fillna(pd.to_datetime(raw, format=fmt, errors="coerce"))
        bad = int((out.isna() & raw.notna()).sum())
        self.df[col] = out
        self._note(f"{col}: parsed mixed formats {formats}, {bad} unparseable")
        return self

    def to_numeric(self, col):
        s = self.df[col]
        if is_numeric_dtype(s):                          # already numbers: nothing to do
            return self
        was_text = int((pd.to_numeric(s, errors="coerce").isna() & s.notna()).sum())
        txt = s.astype("string").str.lower().str.replace(r"rs|₹|,", "", regex=True).str.strip()
        txt = txt.replace(WORDS)
        self.df[col] = pd.to_numeric(txt, errors="coerce").astype("float64")
        bad = int((self.df[col].isna() & s.notna()).sum())
        self._note(f"{col}: converted {was_text} text values to numbers, {bad} could not be converted")
        return self

    def fill_missing(self, col, value):
        n = int(self.df[col].isna().sum())
        self.df[col] = self.df[col].fillna(value)
        self._note(f"{col}: filled {n} missing with {value!r}")
        return self

    def strip_text(self, col):
        self.df[col] = self.df[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        return self

    def missing_report(self):
        m = self.df.isna().sum()
        return m[m > 0].to_dict()