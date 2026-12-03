import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from costo_operativo import (  # noqa: E402
    calcular_costo_operativo,
    calcular_costo_operativo_detalle,
    contratos_en_conflicto,
    costo_base,
    fraccion_mes_transcurrida,
    hombre_mes_dax,
    horas_por_mes,
    multiplicador_tipologia,
    salario_bono_a_la_fecha,
    suma_con_vacios,
)


def lineas(filas):
    """filas: (employee_id, fecha, unit_amount, tipologia[, proyecto])"""
    df = pd.DataFrame(
        filas,
        columns=["employee_id", "fecha_registro", "unit_amount", "x_tipologia", "key"][: len(filas[0])],
    )
    return df


def contratos(filas):
    return pd.DataFrame(
        filas,
        columns=["employee_id", "date_start", "date_end", "wage", "x_bono_adicional", "state"],
    )


# ---------------------------------------------------------------- multiplicador
@pytest.mark.parametrize("tip,esperado", [(1, 2.0), (2, 2.1), (3, 1.6), (4, 1.6), (5, 1.0), (0, 1.0)])
def test_multiplicador_por_tipologia(tip, esperado):
    assert multiplicador_tipologia(pd.Series([float(tip)])).iloc[0] == esperado


def test_multiplicador_tipologia_nula_es_uno():
    assert multiplicador_tipologia(pd.Series([np.nan])).iloc[0] == 1.0


# -------------------------------------------------------------------- DIVIDE
def test_hombre_mes_denominador_cero_o_nulo_es_vacio():
    hm = hombre_mes_dax(pd.Series([5.0, 5.0, 0.0, np.nan]), pd.Series([0.0, np.nan, 10.0, 10.0]))
    assert np.isnan(hm.iloc[0]) and np.isnan(hm.iloc[1])
    assert hm.iloc[2] == 0.0
    assert np.isnan(hm.iloc[3])


# ---------------------------------------------------------------- costo base
def test_costo_base_semantica_blank():
    hm = pd.Series([0.5, 0.5, 0.5, np.nan])
    sal = pd.Series([1000.0, np.nan, np.nan, 1000.0])
    bono = pd.Series([140.0, 140.0, np.nan, 140.0])
    cb = costo_base(hm, sal, bono)
    assert cb.iloc[0] == pytest.approx(0.5 * 1000 + 0.5 * 100)
    assert cb.iloc[1] == pytest.approx(0.5 * 100)  # salario vacio: solo bono
    assert np.isnan(cb.iloc[2])  # ambos vacios
    assert np.isnan(cb.iloc[3])  # hombre mes vacio


# ------------------------------------------------------------ contratos
def test_contrato_historico_y_vigente_sin_fecha_fin():
    c = contratos(
        [
            (1, "2020-01-01", "2022-12-31", 1000, 0, "close"),
            (1, "2023-01-01", None, 2000, 140, "open"),
        ]
    )
    l = lineas([(1, "2021-06-15", 1, 1), (1, "2023-01-01", 1, 1), (1, "2022-12-31", 1, 1)])
    r = salario_bono_a_la_fecha(l, c)
    assert r["salario_a_la_fecha"].tolist() == [1000, 2000, 1000]
    assert r["bono_a_la_fecha"].tolist() == [0, 140, 0]


def test_empleado_sin_contrato_vigente_o_sin_contratos():
    c = contratos([(1, "2023-01-01", "2023-12-31", 1000, 0, "open")])
    l = lineas([(1, "2022-06-01", 1, 1), (2, "2023-06-01", 1, 1)])
    r = salario_bono_a_la_fecha(l, c)
    assert r["salario_a_la_fecha"].isna().all()
    assert (r["n_contratos_vigentes"] == 0).all()


def test_contratos_solapados_valores_distintos_da_vacio_y_marca_conflicto():
    c = contratos(
        [
            (1, "2023-01-01", None, 1000, 0, "open"),
            (1, "2023-06-01", None, 2000, 0, "open"),
        ]
    )
    l = lineas([(1, "2023-03-01", 1, 1), (1, "2023-07-01", 1, 1)])
    r = salario_bono_a_la_fecha(l, c)
    assert r["salario_a_la_fecha"].iloc[0] == 1000
    assert np.isnan(r["salario_a_la_fecha"].iloc[1])
    assert r["conflicto_contrato"].tolist() == [False, True]
    detalle = calcular_costo_operativo_detalle(l, c)
    listado = contratos_en_conflicto(detalle, l)
    assert len(listado) == 1 and listado["employee_id"].iloc[0] == 1


def test_contratos_solapados_mismo_valor_devuelve_el_valor():
    c = contratos(
        [
            (1, "2023-01-01", None, 1000, 0, "open"),
            (1, "2023-01-01", None, 1000, 0, "open"),
        ]
    )
    r = salario_bono_a_la_fecha(lineas([(1, "2023-03-01", 1, 1)]), c)
    assert r["salario_a_la_fecha"].iloc[0] == 1000
    assert not r["conflicto_contrato"].iloc[0]


def test_filtro_de_estado_configurable():
    c = contratos(
        [
            (1, "2023-01-01", None, 1000, 0, "open"),
            (1, "2023-01-01", None, 9999, 0, "cancel"),
        ]
    )
    l = lineas([(1, "2023-03-01", 1, 1)])
    sin_filtro = salario_bono_a_la_fecha(l, c)
    con_filtro = salario_bono_a_la_fecha(l, c, estados_validos=["open"])
    assert np.isnan(sin_filtro["salario_a_la_fecha"].iloc[0])
    assert con_filtro["salario_a_la_fecha"].iloc[0] == 1000


# ---------------------------------------------------------- horas por mes
def test_horas_por_mes_suma_todos_los_proyectos_y_solo_el_mes():
    l = lineas(
        [
            (1, "2026-11-02", 10, 1, "A"),
            (1, "2026-11-20", 30, 1, "B"),
            (1, "2026-10-31", 5, 1, "A"),
            (2, "2026-11-05", 7, 1, "A"),
        ]
    )
    h = horas_por_mes(l)
    assert h.tolist() == [40, 40, 5, 7]


def test_horas_por_mes_no_es_192_en_el_mes_actual():
    hoy = pd.Timestamp.today().normalize()
    l = lineas([(1, hoy, 8, 1)])
    assert horas_por_mes(l).iloc[0] == 8


# ----------------------------------------------------- costo operativo total
def test_costo_operativo_caso_completo():
    c = contratos([(1, "2020-01-01", None, 1000.0, 140.0, "open")])
    l = lineas(
        [
            (1, "2026-11-02", 10, 1, "A"),
            (1, "2026-11-20", 30, 1, "B"),
        ]
    )
    costo = calcular_costo_operativo(l, c)
    # horas del mes = 40; HM = 10/40 y 30/40; base = HM*(1000 + 100); x2.0
    assert costo.iloc[0] == pytest.approx(0.25 * 1100 * 2.0)
    assert costo.iloc[1] == pytest.approx(0.75 * 1100 * 2.0)
    assert costo.sum() == pytest.approx(1100 * 2.0)


def test_cuatro_tipologias_y_otra():
    c = contratos([(i, "2020-01-01", None, 1000.0, 0.0, "open") for i in range(1, 6)])
    l = lineas([(i, "2026-11-02", 10, i) for i in range(1, 6)])
    costo = calcular_costo_operativo(l, c)
    assert costo.round(6).tolist() == [2000.0, 2100.0, 1600.0, 1600.0, 1000.0]


def test_bono_nulo_y_cero_horas_y_sin_empleado():
    c = contratos([(1, "2020-01-01", None, 1000.0, np.nan, "open")])
    l = lineas(
        [
            (1, "2026-11-02", 10, 1),  # bono nulo: solo salario
            (1, "2026-11-03", 0, 1),  # cero horas: costo 0
            (np.nan, "2026-11-03", 5, 1),  # sin empleado: sin contrato, queda vacio
        ]
    )
    costo = calcular_costo_operativo(l, c)
    assert costo.iloc[0] == pytest.approx((10 / 10) * 1000 * 2.0)
    assert costo.iloc[1] == 0.0
    assert np.isnan(costo.iloc[2])


def test_cero_horas_en_todo_el_mes_da_vacio_por_divide():
    c = contratos([(1, "2020-01-01", None, 1000.0, 0.0, "open")])
    l = lineas([(1, "2026-11-02", 0, 1)])
    assert np.isnan(calcular_costo_operativo(l, c).iloc[0])


def test_no_duplica_ni_reordena_filas_con_contratos_multiples():
    c = contratos(
        [
            (1, "2020-01-01", "2021-12-31", 1000.0, 0.0, "close"),
            (1, "2022-01-01", None, 2000.0, 0.0, "open"),
            (1, "2022-01-01", None, 3000.0, 0.0, "open"),  # solapado
        ]
    )
    l = lineas([(1, "2021-05-01", 8, 1), (1, "2023-05-01", 8, 1), (1, "2023-05-02", 8, 1)])
    l.index = [10, 5, 7]
    d = calcular_costo_operativo_detalle(l, c)
    assert d.index.tolist() == [10, 5, 7]
    assert len(d) == len(l)


def test_agrupar_por_proyecto_o_empleado_conserva_el_total():
    c = contratos([(1, "2020-01-01", None, 1000.0, 0.0, "open"), (2, "2020-01-01", None, 2000.0, 0.0, "open")])
    l = lineas(
        [
            (1, "2026-11-02", 10, 1, "A"),
            (1, "2026-11-03", 30, 1, "B"),
            (2, "2026-11-02", 20, 2, "A"),
        ]
    )
    l["costo_operativo"] = calcular_costo_operativo(l, c)
    total = l["costo_operativo"].sum()
    assert l.groupby("key")["costo_operativo"].apply(suma_con_vacios).sum() == pytest.approx(total)
    assert l.groupby("employee_id")["costo_operativo"].apply(suma_con_vacios).sum() == pytest.approx(total)


def test_suma_con_vacios_grupo_totalmente_vacio():
    assert np.isnan(suma_con_vacios(pd.Series([np.nan, np.nan])))
    assert suma_con_vacios(pd.Series([np.nan, 2.0])) == 2.0


# ------------------------------------------------- mes en curso (proporcional)
EN_CURSO = dict(mes_en_curso=(2026, 12), dias_laborales=21, dias_transcurridos=3)


def test_fraccion_3_de_21_solo_en_el_mes_en_curso():
    f = fraccion_mes_transcurrida(pd.Series(["2026-12-02", "2026-11-10"]), 2026, 12, 21, 3)
    assert f.iloc[0] == pytest.approx(3 / 21)
    assert f.iloc[1] == 1.0  # otro mes: completo


def test_fraccion_valida_los_dias():
    with pytest.raises(ValueError):
        fraccion_mes_transcurrida(pd.Series(["2026-12-02"]), 2026, 12, 0, 0)
    with pytest.raises(ValueError):
        fraccion_mes_transcurrida(pd.Series(["2026-12-02"]), 2026, 12, 21, 22)


def test_costo_mes_en_curso_un_proyecto_salario_un_millon():
    c = contratos([(1, "2020-01-01", None, 1_000_000.0, 0.0, "open")])
    l = lineas([(1, "2026-12-01", 8, 99)])  # tipologia 99 -> multiplicador 1.0
    costo = calcular_costo_operativo(l, c, **EN_CURSO)
    assert costo.iloc[0] == pytest.approx(1_000_000 * 3 / 21)  # 142.857, ~143.000


def test_costo_mes_en_curso_varios_proyectos_suma_la_fraccion():
    c = contratos([(1, "2020-01-01", None, 1_000_000.0, 0.0, "open")])
    l = lineas([(1, "2026-12-01", 8, 99), (1, "2026-12-02", 16, 99), (1, "2026-12-03", 8, 99)])
    costo = calcular_costo_operativo(l, c, **EN_CURSO)
    assert costo.sum() == pytest.approx(1_000_000 * 3 / 21)


def test_mes_cerrado_igual_con_y_sin_mes_en_curso():
    c = contratos([(1, "2020-01-01", None, 1_000_000.0, 140.0, "open")])
    l = lineas([(1, "2026-11-02", 10, 1), (1, "2026-11-20", 30, 1)])
    sin = calcular_costo_operativo(l, c)
    con = calcular_costo_operativo(l, c, **EN_CURSO)
    assert con.tolist() == pytest.approx(sin.tolist())
