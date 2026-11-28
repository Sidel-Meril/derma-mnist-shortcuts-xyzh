---
name: process-new-dataset
description: Builds a pandera data contract and a data-quality audit notebook for a new table, using the frozen DataContract wrapper and the integrity-check and integrity-plot rules. Use when the user supplies a new dataset, asks to process a new data structure the way the Harvard example was processed, or asks for data_contract.yaml plus data-quality-audit.ipynb.
disable-model-invocation: true
---

# Process a new dataset

`src/data_contract.py` is frozen. Do not edit it. Do not edit `rules/integrity-checks.md`, `rules/integrity-plots.md`, or `rules/figure-editorial.md`.

The editorial rule for figures is `rules/figure-editorial.md`. Plot files live in the gitignored cache `.cache/figure-review`.

## 0. Copy the data and update config

Copy the files the user gave under `./data`. Do not download them again when they are already there.

Point `src/config.py` at the new table. Keep paths for other datasets. The contract `query` is the parquet path under `data/`.

## 1. Engineer `src/data_contract.yaml`

`data_contract.yaml` is an ancestor of the YAML from [Pandera schema inference](https://pandera.readthedocs.io/en/latest/schema_inference.html):

```python
schema = pa.infer_schema(frame)
print(schema.to_yaml())
```

Rewrite that YAML so the frozen wrapper can load it:

- `dtype` is only `integer`, `string`, or `numeric`. Map boolean and empty columns to `string`.
- Every column has `nullable` and `sources`.
- String columns that need it get `transform: [{str: strip}]`.
- `strict`, `coerce`, and `ordered` are true.
- No `checks` list. No `severity`. No `role` key.
- A contract check is a pandera key on the column (`greater_than`, `greater_than_or_equal_to`, `less_than`, `less_than_or_equal_to`, `isin`, `unique`, and the other built-in keys in `rules/data-contract.md`).
- Do not put chronology in the contract. Sorting the applied frame on a contract column must not change a contract result.

(1) Iteratively add checks based on `rules/integrity-checks.md`, in table order. After each added check, `DataContract.load()` and `contract.validate(contract.apply(frame))` on the real table.

(2) Stop on failure case and move to 2. A check that raises `SchemaErrors`, or that would reject rows the audit must still see, is not kept. That failure is the first analysis in the notebook. Do not add later contract checks after the stop.

`unique` always rejects. Use it only when the real column has no duplicates.

## 2. Scaffold `notebooks/data-quality-audit.ipynb`

(1) Upload data with the data contract. Read the parquet, then validate that uploaded frame: `orders = contract.validate(contract.apply(frame))`.

(2) Start with analysis on the failure cases that stopped the contract.

(3) Do the remaining checks from `rules/integrity-checks.md`.

(4) Add plots to their checks from `rules/integrity-plots.md`.

Bind each role to one contract column, from the dataset documentation. A role with no column stays absent.

- A check whose role is absent has `n_fail` 0 and a detail that says the role is absent.
- A plot whose role is absent is skipped and named. Do not invent a column to draw it.
- Use the event-time grain of the contract. Do not turn an annual key into a daily calendar or shade weekends that do not exist.
- Gaps stay missing. STL and ACF may interpolate only for that figure, and the title must say so.
- One result per check, in rule order, columns `check`, `severity`, `status`, `detail`, `n_fail`. Critical and `n_fail > 0` is `FAIL`. High or Medium and `n_fail > 0` is `WARN`. `n_fail == 0` is `PASS`, except Sampling caveat, which is `INFO`.
- The last cell displays that summary. It raises when a required check is missing or a Critical check is `FAIL`. Otherwise it prints `integrity checks passed`.

## 3. Checks

- All checks from `rules/integrity-checks.md` are applied to the dataset.
- All plots from `rules/integrity-plots.md` whose roles exist are written under `.cache/figure-review` as PNG at 300 dpi plus PDF and SVG, and each PNG satisfies `rules/figure-editorial.md` (numbered title, units, caption, white background, no grid, accessible marks).
- The notebook has been executed, and the last cell shows the summary.
