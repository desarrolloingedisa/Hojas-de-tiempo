# PostgreSQL schema inventory

## Setup

The virtual environment is in `.venv`. Update `.env` with the real PostgreSQL
credentials, then start Jupyter:

```bash
source .venv/bin/activate
jupyter notebook database_schema_inventory.ipynb
```

Run the notebook cells in order. It creates:

- `df_db_schema_summary`: one row per database column, with `read = 1` by default.
- `df_schema_database_table`: distinct tables whose rows have `read = 1`.

To exclude a table, set `read` to `0` for every matching row before running the
final cell. The `.env` file is ignored by Git; `.env.example` is the shareable template.
