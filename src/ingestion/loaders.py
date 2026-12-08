"""Loaders: one class per file format, all with the same interface (load() -> DataFrame)."""
import json
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class BaseLoader(ABC):
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} not found")

    @abstractmethod
    def load(self) -> pd.DataFrame:
        ...

    def __repr__(self):
        return f"{type(self).__name__}({self.path.name})"


class CSVLoader(BaseLoader):
    def load(self):
        return pd.read_csv(self.path)


class ExcelLoader(BaseLoader):
    def __init__(self, path, sheet=0):
        super().__init__(path)
        self.sheet = sheet

    def load(self):
        return pd.read_excel(self.path, sheet_name=self.sheet)


class JSONLoader(BaseLoader):
    def load(self):
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return pd.json_normalize(data) if isinstance(data, list) else pd.json_normalize([data])


LOADERS = {".csv": CSVLoader, ".xlsx": ExcelLoader, ".xls": ExcelLoader, ".json": JSONLoader}


def get_loader(path, **kwargs):
    """Pick the right loader from the file extension."""
    cls = LOADERS.get(Path(path).suffix.lower())
    if cls is None:
        raise ValueError(f"unsupported file type: {path}")
    return cls(path, **kwargs)