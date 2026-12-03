"""Costo operativo por registro de horas, equivalente al DAX de Power BI.

Funciones puras sobre DataFrames de pandas (sin acceso a la base de datos).

Reglas replicadas del DAX:
- Salario y bono "a la fecha": contrato del empleado con
  ``date_start <= fecha`` y (``date_end >= fecha`` o ``date_end`` nulo).
  Equivale a ``SELECTEDVALUE``: si hay un unico valor distinto se devuelve ese
  valor; si hay varios (contratos solapados con valores distintos) o ninguno,
  el resultado es vacio (NaN). No se elige un contrato al azar.
- Horas por mes: suma real de ``unit_amount`` del empleado en el mes del
  registro (todos los proyectos). Decision del usuario: sin la constante 192.
- Hombre mes = unit_amount / horas por mes (``DIVIDE``: denominador 0 o nulo
  da vacio).
- Costo base = HM * salario + HM * (bono / 1.4), con semantica de BLANK:
  un termino vacio se suma como 0 y solo es vacio si faltan ambos.
- Costo operativo = costo base * multiplicador de tipologia
  (1: 2.0, 2: 2.1, 3: 1.6, 4: 1.6, otro o nulo: 1.0).

El calculo se hace al nivel de cada registro, antes de cualquier agrupacion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DIVISOR_BONO = 1.4

MULTIPLICADORES_TIPOLOGIA = {1: 2.0, 2: 2.1, 3: 1.6, 4: 1.6}
MULTIPLICADOR_POR_DEFECTO = 1.0

COLUMNAS_LINEAS = ("employee_id", "fecha_registro", "unit_amount", "x_tipologia")
COLUMNAS_CONTRATOS = ("employee_id", "date_start", "date_end", "wage", "x_bono_adicional")


def _validar_columnas(df: pd.DataFrame, columnas, nombre: str) -> None:
    faltantes = [c for c in columnas if c not in df.columns]
    if faltantes:
        raise KeyError(f"Faltan columnas en {nombre}: {faltantes}")


def _fecha_normalizada(serie: pd.Series) -> pd.Series:
    """Convierte a datetime64 sin hora; los valores invalidos quedan como NaT."""
    return pd.to_datetime(serie, errors="coerce").dt.normalize()


def _valor_unico(grupo, columna: str) -> pd.DataFrame:
    """Equivalente vectorizado de SELECTEDVALUE agrupado.

    Cuenta el nulo como un valor distinto (como hace VALUES en DAX). Devuelve
    el valor si hay exactamente un valor distinto y NaN en cualquier otro caso.
    """
    no_nulos = grupo[columna].nunique()
    hay_nulo = (grupo[columna].size() - grupo[columna].count()) > 0
    distintos = no_nulos + hay_nulo.astype(int)
    maximo = grupo[columna].max()
    valor = maximo.where(distintos == 1)
    return pd.DataFrame({"valor": valor, "distintos": distintos})


def salario_bono_a_la_fecha(
    lineas: pd.DataFrame,
    contratos: pd.DataFrame,
    estados_validos=None,
) -> pd.DataFrame:
    """Salario y bono del contrato vigente en la fecha de cada registro.

    Devuelve un DataFrame con el mismo indice y numero de filas que ``lineas`` y
    las columnas ``salario_a_la_fecha``, ``bono_a_la_fecha``,
    ``n_contratos_vigentes`` y ``conflicto_contrato`` (True cuando hay varios
    valores distintos de salario o bono y el resultado queda vacio).

    ``estados_validos``: None no filtra por ``state`` (igual que el DAX). Una
    lista como ``["open"]`` conserva solo esos estados y requiere la columna
    ``state`` en ``contratos``.
    """
    _validar_columnas(lineas, ("employee_id", "fecha_registro"), "lineas")
    _validar_columnas(contratos, COLUMNAS_CONTRATOS, "contratos")

    c = contratos.copy()
    if estados_validos is not None:
        _validar_columnas(c, ("state",), "contratos")
        c = c[c["state"].isin(list(estados_validos))]
    c["employee_id"] = pd.to_numeric(c["employee_id"], errors="coerce").astype(float)
    c["date_start"] = _fecha_normalizada(c["date_start"])
    c["date_end"] = _fecha_normalizada(c["date_end"])
    c["wage"] = pd.to_numeric(c["wage"], errors="coerce")
    c["x_bono_adicional"] = pd.to_numeric(c["x_bono_adicional"], errors="coerce")
    c = c.dropna(subset=["employee_id"])
    c = c[["employee_id", "date_start", "date_end", "wage", "x_bono_adicional"]]

    claves = pd.DataFrame(
        {
            "employee_id": pd.to_numeric(lineas["employee_id"], errors="coerce").astype(float),
            "fecha": _fecha_normalizada(lineas["fecha_registro"]),
        }
    )
    pares = claves.dropna(subset=["employee_id", "fecha"]).drop_duplicates()

    cruce = pares.merge(c, on="employee_id", how="inner")
    # DAX: un date_start vacio cuenta como menor o igual a cualquier fecha.
    inicio_ok = cruce["date_start"].isna() | (cruce["date_start"] <= cruce["fecha"])
    fin_ok = cruce["date_end"].isna() | (cruce["date_end"] >= cruce["fecha"])
    vigentes = cruce[inicio_ok & fin_ok]

    grupo = vigentes.groupby(["employee_id", "fecha"])
    salario = _valor_unico(grupo, "wage").rename(
        columns={"valor": "salario_a_la_fecha", "distintos": "_distintos_salario"}
    )
    bono = _valor_unico(grupo, "x_bono_adicional").rename(
        columns={"valor": "bono_a_la_fecha", "distintos": "_distintos_bono"}
    )
    resumen = salario.join(bono)
    resumen["n_contratos_vigentes"] = grupo.size()
    resumen["conflicto_contrato"] = (resumen["_distintos_salario"] > 1) | (
        resumen["_distintos_bono"] > 1
    )
    resumen = resumen[
        ["salario_a_la_fecha", "bono_a_la_fecha", "n_contratos_vigentes", "conflicto_contrato"]
    ].reset_index()

    salida = claves.merge(resumen, on=["employee_id", "fecha"], how="left", validate="many_to_one")
    if len(salida) != len(lineas):
        raise AssertionError("El cruce con contratos cambio el numero de filas")
    salida.index = lineas.index
    salida["n_contratos_vigentes"] = salida["n_contratos_vigentes"].fillna(0).astype(int)
    salida["conflicto_contrato"] = salida["conflicto_contrato"].fillna(False).astype(bool)
    return salida[
        ["salario_a_la_fecha", "bono_a_la_fecha", "n_contratos_vigentes", "conflicto_contrato"]
    ]


def horas_por_mes(lineas: pd.DataFrame) -> pd.Series:
    """Horas reales del empleado en el mes del registro (todos los proyectos).

    Debe recibir el historico completo, sin filtrar por periodo ni proyecto.
    Los registros sin empleado se agrupan entre si, como hace el DAX con
    ``employee_id = BLANK``.
    """
    _validar_columnas(lineas, ("employee_id", "fecha_registro", "unit_amount"), "lineas")
    fecha = _fecha_normalizada(lineas["fecha_registro"])
    base = pd.DataFrame(
        {
            "employee_id": pd.to_numeric(lineas["employee_id"], errors="coerce"),
            "anno": fecha.dt.year,
            "mes": fecha.dt.month,
            "unit_amount": pd.to_numeric(lineas["unit_amount"], errors="coerce"),
        },
        index=lineas.index,
    )
    horas = base.groupby(["employee_id", "anno", "mes"], dropna=False)["unit_amount"].transform("sum")
    horas[fecha.isna()] = np.nan
    return horas.rename("horas_por_mes")


def hombre_mes_dax(unit_amount: pd.Series, horas_mes: pd.Series) -> pd.Series:
    """DIVIDE(unit_amount, horas_mes): vacio si el denominador es 0 o nulo."""
    numerador = pd.to_numeric(unit_amount, errors="coerce")
    denominador = pd.to_numeric(horas_mes, errors="coerce")
    seguro = denominador.where(denominador.notna() & (denominador != 0))
    return (numerador / seguro).rename("hombre_mes_dax")


def costo_base(hombre_mes: pd.Series, salario: pd.Series, bono: pd.Series) -> pd.Series:
    """HM*salario + HM*(bono/1.4) con la semantica de BLANK de DAX."""
    termino_salario = hombre_mes * salario
    termino_bono = hombre_mes * (bono / DIVISOR_BONO)
    # fill_value=0: un termino vacio se suma como 0; si faltan ambos queda NaN.
    return termino_salario.add(termino_bono, fill_value=0).rename("costo_base")


def multiplicador_tipologia(tipologia: pd.Series) -> pd.Series:
    """Multiplicador por tipologia; cualquier otro valor o nulo da 1.0."""
    t = pd.to_numeric(tipologia, errors="coerce")
    condiciones = [t == k for k in MULTIPLICADORES_TIPOLOGIA]
    valores = list(MULTIPLICADORES_TIPOLOGIA.values())
    return pd.Series(
        np.select(condiciones, valores, default=MULTIPLICADOR_POR_DEFECTO),
        index=tipologia.index,
        name="multiplicador_tipologia",
    )


def fraccion_mes_transcurrida(
    fechas: pd.Series,
    anno: int,
    mes: int,
    dias_laborales: int,
    dias_transcurridos: int,
) -> pd.Series:
    """Fraccion de dias habiles transcurridos, solo para el mes (anno, mes).

    Los registros de ese mes reciben ``dias_transcurridos / dias_laborales`` (ambos los
    ingresa el usuario, ya descontando festivos). Los demas meses reciben 1.0.
    """
    if dias_laborales <= 0:
        raise ValueError("dias_laborales debe ser mayor que 0")
    if not 0 <= dias_transcurridos <= dias_laborales:
        raise ValueError("dias_transcurridos debe estar entre 0 y dias_laborales")
    fecha = _fecha_normalizada(fechas)
    fraccion = pd.Series(1.0, index=fechas.index, name="fraccion_mes")
    en_curso = (fecha.dt.year == int(anno)) & (fecha.dt.month == int(mes))
    fraccion[en_curso] = dias_transcurridos / dias_laborales
    return fraccion


def calcular_costo_operativo_detalle(
    df_lineas: pd.DataFrame,
    contratos: pd.DataFrame,
    estados_validos=None,
    mes_en_curso=None,
    dias_laborales=None,
    dias_transcurridos=None,
) -> pd.DataFrame:
    """Calcula el costo operativo por registro y devuelve los pasos intermedios.

    ``df_lineas`` debe traer el historico completo con las columnas
    ``employee_id``, ``fecha_registro``, ``unit_amount`` y ``x_tipologia``.
    El resultado conserva el indice y el numero de filas de ``df_lineas``.

    ``mes_en_curso=(anno, mes)`` junto con ``dias_laborales`` y ``dias_transcurridos``:
    el hombre mes de ese mes se multiplica por dias_transcurridos / dias_laborales.
    Sin ellos (None) no se prorratea nada.
    """
    _validar_columnas(df_lineas, COLUMNAS_LINEAS, "df_lineas")

    contrato = salario_bono_a_la_fecha(df_lineas, contratos, estados_validos)
    horas = horas_por_mes(df_lineas)
    hombre_mes = hombre_mes_dax(df_lineas["unit_amount"], horas)
    if mes_en_curso is None:
        fraccion = pd.Series(1.0, index=df_lineas.index, name="fraccion_mes")
    else:
        anno, mes = mes_en_curso
        fraccion = fraccion_mes_transcurrida(
            df_lineas["fecha_registro"], anno, mes, dias_laborales, dias_transcurridos
        )
    hombre_mes = (hombre_mes * fraccion).rename("hombre_mes_dax")
    base = costo_base(hombre_mes, contrato["salario_a_la_fecha"], contrato["bono_a_la_fecha"])
    mult = multiplicador_tipologia(df_lineas["x_tipologia"])

    detalle = pd.concat([contrato, horas, fraccion, hombre_mes, base, mult], axis=1)
    detalle["costo_operativo"] = base * mult
    if len(detalle) != len(df_lineas):
        raise AssertionError("El calculo del costo operativo cambio el numero de filas")
    return detalle


def calcular_costo_operativo(
    df_lineas: pd.DataFrame,
    contratos: pd.DataFrame,
    estados_validos=None,
    mes_en_curso=None,
    dias_laborales=None,
    dias_transcurridos=None,
) -> pd.Series:
    """Costo operativo por registro (NaN cuando DAX devolveria vacio)."""
    detalle = calcular_costo_operativo_detalle(
        df_lineas, contratos, estados_validos, mes_en_curso, dias_laborales, dias_transcurridos
    )
    return detalle["costo_operativo"]


def contratos_en_conflicto(detalle: pd.DataFrame, df_lineas: pd.DataFrame) -> pd.DataFrame:
    """Empleados y fechas con varios valores distintos de salario o bono vigentes."""
    marcas = pd.DataFrame(
        {
            "employee_id": df_lineas["employee_id"],
            "fecha_registro": _fecha_normalizada(df_lineas["fecha_registro"]),
            "n_contratos_vigentes": detalle["n_contratos_vigentes"],
        }
    )
    return (
        marcas[detalle["conflicto_contrato"]]
        .drop_duplicates()
        .sort_values(["employee_id", "fecha_registro"])
        .reset_index(drop=True)
    )


def suma_con_vacios(serie: pd.Series):
    """Suma de un grupo que devuelve NaN si todos los valores son vacios (SUMX/BLANK)."""
    return serie.sum(min_count=1)
