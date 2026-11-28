"""Data contract wrapper around a pandera dataframe schema.

``load`` reads ``data_contract.yaml`` and passes every column key pandera
understands to ``from_yaml``. ``sources``, ``transform``, and ``values`` stay
on the wrapper. ``apply`` only runs those transforms. After the frame is
uploaded, the caller checks it with ``validate``, which runs
``schema.validate(..., lazy=True)``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import attrs
import pandas as pd
import pandera.pandas as pa
import yaml
from pandera.io.pandas_io import from_yaml

_CONTRACT_PATH = Path(__file__).resolve().parent / "data_contract.yaml"
_PANDERA_DTYPE = {"integer": "int64", "numeric": "float64", "string": "str"}
# Keys the wrapper owns. Everything else on a column is pandera's format.
_OURS = frozenset({"sources", "transform", "values", "checks"})
_EXTRACT = re.compile(r"""extract\(r?["'](.+)["'],\s*expand=(True|False)\)""")
_FILLNA = re.compile(r"fillna\(([^)]+)\)")
_QUERY = re.compile(r"""^(\w+)\s*==\s*(['"])(.*)\2$""")


@attrs.define(frozen=True, slots=True)
class Step:
    """One transform step. Subclasses parse a YAML item and apply it."""

    @classmethod
    def parse(cls, item: dict[str, Any]) -> Step:
        if "str" in item:
            return StrStep(str(item["str"]))
        if "num" in item:
            return NumStep(str(item["num"]))
        if "query" in item:
            value = None if item.get("value") is None else str(item["value"])
            return QueryStep(str(item["query"]), value)
        if "map" in item:
            fallback = None if item.get("fallback") is None else str(item["fallback"])
            return MapStep(str(item["map"]), fallback)
        raise ValueError(f"unknown transform step: {item}")

    def apply(
        self,
        series: pd.Series,
        column: DataColumn,
        frame: pd.DataFrame,
        built: dict[str, pd.Series],
        by_name: dict[str, DataColumn],
    ) -> pd.Series:
        raise NotImplementedError(type(self).__name__)


@attrs.define(frozen=True, slots=True)
class StrStep(Step):
    arg: str

    def apply(
        self,
        series: pd.Series,
        column: DataColumn,
        frame: pd.DataFrame,
        built: dict[str, pd.Series],
        by_name: dict[str, DataColumn],
    ) -> pd.Series:
        del column, frame, built, by_name
        text = series.astype("string")
        if self.arg == "lower":
            return text.str.lower()
        if self.arg == "strip":
            return text.str.strip()
        if self.arg == "upper":
            return text.str.upper()
        if self.arg == "str[0]":
            return text.str[0]
        extracted = _EXTRACT.fullmatch(self.arg)
        if extracted is not None:
            pattern, expand = extracted.groups()
            return text.str.extract(pattern, expand=expand == "True")
        raise ValueError(f"unknown string transform: {self.arg}")


@attrs.define(frozen=True, slots=True)
class NumStep(Step):
    arg: str

    def apply(
        self,
        series: pd.Series,
        column: DataColumn,
        frame: pd.DataFrame,
        built: dict[str, pd.Series],
        by_name: dict[str, DataColumn],
    ) -> pd.Series:
        del column, frame, built, by_name
        if self.arg == "to_int":
            return pd.to_numeric(series, errors="coerce")
        filled = _FILLNA.fullmatch(self.arg)
        if filled is not None:
            return series.fillna(float(filled.group(1)))
        raise ValueError(f"unknown numeric transform: {self.arg}")


@attrs.define(frozen=True, slots=True)
class QueryStep(Step):
    arg: str
    value: str | None = None

    def apply(
        self,
        series: pd.Series,
        column: DataColumn,
        frame: pd.DataFrame,
        built: dict[str, pd.Series],
        by_name: dict[str, DataColumn],
    ) -> pd.Series:
        del by_name
        matched = _QUERY.fullmatch(self.arg)
        if matched is None:
            raise ValueError(f"{column.name}: cannot read query {self.arg!r}")
        subject_name = matched.group(1)
        literal = matched.group(3)
        if subject_name == column.name:
            subject = series
        elif subject_name in built:
            subject = built[subject_name]
        else:
            subject = frame[subject_name]
        mask = subject.astype("string").eq(literal)
        replacement = pd.NA if self.value == "pd.NA" else self.value
        return series.mask(mask, replacement)


@attrs.define(frozen=True, slots=True)
class MapStep(Step):
    arg: str
    fallback: str | None = None

    def apply(
        self,
        series: pd.Series,
        column: DataColumn,
        frame: pd.DataFrame,
        built: dict[str, pd.Series],
        by_name: dict[str, DataColumn],
    ) -> pd.Series:
        del frame, built
        table = self._table(column, by_name)
        text = series.astype("string")
        if isinstance(table, dict):
            mapped = text.map(table)
        else:
            allowed = {str(item) for item in table}
            mapped = text.where(text.isin(allowed), pd.NA)
        if self.fallback is None:
            return mapped
        return mapped.fillna(self.fallback)

    def _table(
        self,
        column: DataColumn,
        by_name: dict[str, DataColumn],
    ) -> dict[str, str] | tuple[Any, ...]:
        if self.arg.startswith("${") and self.arg.endswith(".values}"):
            name = self.arg[2 : -len(".values}")]
            target = by_name.get(name, column)
            if target.value_map is not None:
                return dict(target.value_map)
            if target.values is not None:
                return target.values
        if column.value_map is not None:
            return dict(column.value_map)
        if column.values is not None:
            return column.values
        raise ValueError(f"{column.name}: map {self.arg} has no values")


@attrs.define(frozen=True, slots=True)
class DataColumn:
    name: str
    dtype: str
    nullable: bool
    sources: tuple[str, ...]
    values: tuple[Any, ...] | None = None
    value_map: tuple[tuple[str, str], ...] | None = None
    transform: tuple[Step, ...] = ()

    def allowed(self) -> tuple[str, ...] | None:
        if self.value_map is not None:
            return tuple(dict.fromkeys(value for _, value in self.value_map))
        if self.values is None:
            return None
        return tuple(str(item) for item in self.values)


@attrs.define(frozen=True, slots=True)
class DataContract:
    version: int
    columns: tuple[DataColumn, ...]
    schema: pa.DataFrameSchema
    query: str = ""

    @classmethod
    def load(cls, path: Path | None = None) -> DataContract:
        raw = yaml.safe_load((path or _CONTRACT_PATH).read_text(encoding="utf-8")) or {}
        column_specs = raw.get("columns") or {}
        columns = tuple(cls._column(name, spec or {}) for name, spec in column_specs.items())
        return cls(
            version=int(raw.get("version", 0)),
            columns=columns,
            schema=cls._pandera_document(raw),
            query=str(raw.get("query") or ""),
        )

    @staticmethod
    def _pandera_document(raw: dict[str, Any]) -> pa.DataFrameSchema:
        columns: dict[str, Any] = {}
        for name, spec in (raw.get("columns") or {}).items():
            spec = dict(spec or {})
            column = {key: value for key, value in spec.items() if key not in _OURS}
            dtype = str(column.get("dtype", "string"))
            if dtype not in _PANDERA_DTYPE:
                raise ValueError(f"{name}: unknown dtype {dtype}")
            column["dtype"] = _PANDERA_DTYPE[dtype]
            columns[str(name)] = column
        context = {
            "schema_type": raw.get("schema_type", "dataframe"),
            "api": raw.get("api", "pandas"),
            "columns": columns,
            "strict": bool(raw.get("strict", True)),
            "coerce": bool(raw.get("coerce", True)),
            "ordered": bool(raw.get("ordered", True)),
        }

        return from_yaml(yaml.safe_dump(context, sort_keys=False))

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Process source columns into the contract columns. Does not validate."""
        return self._process(frame)

    def _process(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Run each column's transform steps and return the contract columns."""
        built: dict[str, pd.Series] = {}
        by_name = {column.name: column for column in self.columns}
        for column in self.columns:
            source = column.sources[0] if column.sources else column.name
            series = built[source] if source in built else frame[source]
            for step in column.transform:
                series = step.apply(series, column, frame, built, by_name)
            built[column.name] = self._finish(series, column.dtype)
        ordered = [column.name for column in self.columns]
        return pd.DataFrame({name: built[name] for name in ordered}, index=frame.index)

    def validate(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Check ``frame`` with the pandera schema loaded from the contract."""
        return pd.DataFrame(self.schema.validate(frame, lazy=True))

    @staticmethod
    def _column(name: str, spec: dict[str, Any]) -> DataColumn:
        raw_values = spec.get("values")
        values: tuple[Any, ...] | None = None
        value_map: tuple[tuple[str, str], ...] | None = None
        if raw_values is not None:
            items_are_maps = all(isinstance(item, dict) and len(item) == 1 for item in raw_values)
            mapped = isinstance(raw_values, list) and bool(raw_values) and items_are_maps
            if mapped:
                pairs = []
                for item in raw_values:
                    key, value = next(iter(item.items()))
                    pairs.append((str(key), str(value)))
                value_map = tuple(pairs)
            else:
                values = tuple(raw_values)
        steps = tuple(Step.parse(item) for item in (spec.get("transform") or ()))
        sources = spec.get("sources") or ()
        return DataColumn(
            name=str(name),
            dtype=str(spec.get("dtype", "string")),
            nullable=bool(spec.get("nullable", True)),
            sources=tuple(str(item) for item in sources),
            values=values,
            value_map=value_map,
            transform=steps,
        )

    @staticmethod
    def _finish(series: pd.Series, dtype: str) -> pd.Series:
        if dtype == "integer":
            return pd.to_numeric(series, errors="coerce").astype(int)
        if dtype == "numeric":
            return pd.to_numeric(series, errors="coerce").astype("float64")
        return series.astype("string")
