#!/usr/bin/env python
# coding: utf-8

# # PostgreSQL database schema inventory
# 
# This notebook reads all user-visible PostgreSQL schemas, tables, views, and columns. It creates `df_db_schema_summary` with `read = 1` by default, followed by a distinct list of enabled tables in `df_schema_database_table`.

# In[105]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sqlalchemy import text

from db_connection import get_database_name, get_engine

engine = get_engine()
database_name = get_database_name()
print(f'Ready to inspect: {database_name}')


# In[ ]:





# ## Read the database structure
# 
# `information_schema.columns` returns one row per column. PostgreSQL system schemas are excluded so the result describes application data that the configured user can see.

# In[106]:


schema_query = text("""
    SELECT
        table_schema AS schema,
        table_catalog AS database,
        table_name AS table,
        column_name AS colum
    FROM information_schema.columns
    WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
      AND table_schema NOT LIKE 'pg_toast%'
      AND table_schema NOT LIKE 'pg_temp_%'
    ORDER BY table_schema, table_name, ordinal_position
""")

with engine.connect() as connection:
    df_db_schema_summary = pd.read_sql(schema_query, connection)

df_db_schema_summary['read'] = 1
df_db_schema_summary = df_db_schema_summary[
    ['schema', 'database', 'table', 'colum', 'read']
]
df_db_schema_summary.tail(2)


# In[107]:


print(f'Columns found: {len(df_db_schema_summary):,}')
print(f'Tables found: {df_db_schema_summary[["schema", "table"]].drop_duplicates().shape[0]:,}')
df_db_schema_summary.groupby('schema', as_index=False).agg(
    tables=('table', 'nunique'),
    columns=('colum', 'count'),
)


# ## Choose which tables can be read
# 
# All tables start with `read = 1`. To disable a table, set all its column rows to `0` before running the final cell. Example: `df_db_schema_summary.loc[(df_db_schema_summary['schema'] == 'public') & (df_db_schema_summary['table'] == 'secret_table'), 'read'] = 0`.

# In[108]:


valid_read_values = {0, 1}
actual_read_values = set(df_db_schema_summary['read'].dropna().unique())
if not actual_read_values.issubset(valid_read_values):
   raise ValueError("The 'read' column may contain only 0 or 1.")

tablas_permitidas = {'account_analytic_line', 'hr_employee', 'project_project'}

df_schema_database_table = ( 
   df_db_schema_summary.loc
        [df_db_schema_summary['read'].eq(1)
        & df_db_schema_summary['table'].isin(tablas_permitidas),
        ['schema', 'database', 'table'],
        ]
        .drop_duplicates()
            .sort_values(['schema', 'table']).reset_index(drop=True)
)

df_schema_database_table


# In[ ]:


df_account_analytic_line = pd.read_sql(
   "SELECT * FROM public.account_analytic_line",
   engine
)
df_account_analytic_line = df_account_analytic_line.rename(columns={"date":"fecha_registro"})
df_account_analytic_line.head(5)


# In[124]:


df_account_analytic_line.count()


# In[110]:


df_hr_employee = pd.read_sql(
   "SELECT * FROM public.hr_employee",
   engine
)
df_hr_employee.head(5)


# In[125]:


df_hr_employee.count()


# In[111]:


df_project_project = pd.read_sql(
   "SELECT * FROM public.project_project",
   engine
)

df_project_project.head(5)


# In[126]:


df_project_project.count()


# In[144]:


projects = df_project_project[
    ["id", "name"]
].rename(columns={
    "id": "project_id",
    "name": "project_name"
})

employees = df_hr_employee[
    ["id", "name"]
].rename(columns={
    "id": "employee_id",
    "name": "employee_name"
})

df_merged = (
    df_account_analytic_line
    .merge(
        projects,
        how="left",
        on="project_id",
       ## validate="many_to_one"
    )
    .merge(
        employees,
        how="left",
        on="employee_id",
        ##validate="many_to_one"
    )
)


# In[145]:


df_merged.info()


# 

# In[146]:


df_merged.count()


# In[147]:


df_merged = df_merged[["name", "employee_name","unit_amount","fecha_registro"]]
df_merged["fecha_registro"] = pd.to_datetime(df_merged["fecha_registro"],errors="coerce")
df_merged["mes"] = df_merged["fecha_registro"].dt.month
df_merged["anno"] = df_merged["fecha_registro"].dt.year


# In[148]:


df_merged.count()


# In[149]:


df_agregado = (
    df_merged.groupby(
        ["name", "employee_name", "mes", "anno"],
        as_index = False,
        dropna=False
    )
    .agg(unit_amount=("unit_amount", "sum"))
    .rename(columns={"name": "Proyecto"})
    .rename(columns={"employee_name": "Nombre Colaborador"})
    .rename(columns= {"unit_amount": "Horas_Reportadas"})
)


# In[150]:


df_agregado_2026 = df_agregado[df_agregado["anno"]==2026].copy()


# In[153]:


df_agregado_2026 = df_agregado_2026[df_agregado_2026["mes"]==8]
df_agregado_2026


# In[156]:


import numpy as np
import pandas as pd

# Asegurar que la columna sea numérica
df_agregado_2026["Horas_Reportadas"] = pd.to_numeric(
    df_agregado_2026["Horas_Reportadas"],
    errors="coerce"
)

condiciones = [
    df_agregado_2026["Horas_Reportadas"].isna() | (df_agregado_2026["Horas_Reportadas"] == 0),
    (df_agregado_2026["Horas_Reportadas"] > 0) & (df_agregado_2026["Horas_Reportadas"] < 80),
    (df_agregado_2026["Horas_Reportadas"] >= 80) & (df_agregado_2026["Horas_Reportadas"] < 160),
    df_agregado_2026["Horas_Reportadas"] == 160,
    df_agregado_2026["Horas_Reportadas"] > 160
]

estados = [
    "🔴 Sin registro",
    "🟡 Por debajo de la meta",
    "🔵 En progreso",
    "🟢 Meta cumplida",
    "🟣 Meta superada"
]

df_agregado_2026["estado"] = np.select(
    condiciones,
    estados,
    default="🔴 Sin registro"
)


# In[164]:


from pathlib import Path
import openpyxl 


# Crear la carpeta reporte_out si no existe
carpeta_salida = Path("reporte_out")
carpeta_salida.mkdir(parents=True, exist_ok=True)

# Definir la ruta y el nombre del archivo
archivo_salida = carpeta_salida / "reporte de registro de horas.xlsx"

# Exportar el DataFrame sin incluir el índice
df_agregado_2026.to_excel(
    archivo_salida,
    index=False,
    sheet_name="Registro de horas"
)

print(f"Reporte generado correctamente en: {archivo_salida.resolve()}")

