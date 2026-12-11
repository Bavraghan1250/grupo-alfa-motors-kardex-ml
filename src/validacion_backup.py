import os
import shutil
from datetime import datetime
import pandas as pd


COLUMNAS_REQUERIDAS_VENTAS = ["Fecha de movimiento", "Cod_producto", "Salida"]


def validar_archivo_ventas(df: pd.DataFrame, cat_df: pd.DataFrame):
    """
    Valida estructura, tipos de datos, cantidades positivas y pertenencia al catálogo de SKUs.
    Retorna: (es_valido: bool, mensajes: list[str], df_limpio: pd.DataFrame)
    """
    mensajes = []
    if df is None or df.empty:
        return False, ["El archivo subido está vacío o no contiene registros."], pd.DataFrame()

    df_clean = df.copy()
    df_clean.columns = [str(c).strip() for c in df_clean.columns]

    # Alias amigables por si el ERP exporta encabezados ligeramente distintos
    alias_cols = {
        "Fecha": "Fecha de movimiento",
        "Fecha_movimiento": "Fecha de movimiento",
        "Codigo": "Cod_producto",
        "SKU": "Cod_producto",
        "Cantidad": "Salida",
    }
    for orig, dest in alias_cols.items():
        if orig in df_clean.columns and dest not in df_clean.columns:
            df_clean = df_clean.rename(columns={orig: dest})

    faltantes = [c for c in COLUMNAS_REQUERIDAS_VENTAS if c not in df_clean.columns]
    if faltantes:
        return (
            False,
            [f"Faltan columnas obligatorias en el archivo: {', '.join(faltantes)}. Columnas esperadas: {', '.join(COLUMNAS_REQUERIDAS_VENTAS)}."],
            pd.DataFrame(),
        )

    df_clean = df_clean.dropna(how="all").copy()
    df_clean["Cod_producto"] = df_clean["Cod_producto"].astype(str).str.strip()
    df_clean["Fecha de movimiento"] = pd.to_datetime(df_clean["Fecha de movimiento"], errors="coerce")
    df_clean["Salida"] = pd.to_numeric(df_clean["Salida"], errors="coerce")

    fechas_invalidas = int(df_clean["Fecha de movimiento"].isna().sum())
    if fechas_invalidas > 0:
        mensajes.append(f"Se descartaron {fechas_invalidas} fila(s) con formato de fecha inválido.")
        df_clean = df_clean.dropna(subset=["Fecha de movimiento"])

    salidas_invalidas = int((df_clean["Salida"].isna() | (df_clean["Salida"] <= 0)).sum())
    if salidas_invalidas > 0:
        mensajes.append(f"Se descartaron {salidas_invalidas} fila(s) con cantidad 'Salida' nula, cero o negativa.")
        df_clean = df_clean[df_clean["Salida"] > 0]

    if df_clean.empty:
        mensajes.append("No quedaron filas válidas para procesar después de la limpieza.")
        return False, mensajes, pd.DataFrame()

    skus_catalogo = set(cat_df["Cod_producto"].astype(str).str.strip().unique())
    skus_no_catalogados = sorted(set(df_clean["Cod_producto"].unique()) - skus_catalogo)
    if skus_no_catalogados:
        muestra = ", ".join(skus_no_catalogados[:5])
        mensajes.append(
            f"Aviso: {len(skus_no_catalogados)} código(s) SKU no figuran en el catálogo maestro de 300 productos ({muestra}). Se evaluarán usando sus características de familia."
        )

    return True, mensajes, df_clean.reset_index(drop=True)


def crear_respaldo_estado(etiqueta: str = "auto", max_backups: int = 15) -> str:
    """Guarda una copia instantánea del histórico CSV y del modelo entrenado antes de modificarlos."""
    os.makedirs("data/backups", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    carpeta_bkp = os.path.join("data", "backups", f"backup_{ts}_{etiqueta}")
    os.makedirs(carpeta_bkp, exist_ok=True)

    hist_src = "data/processed/kardex_historico_anonimizado.csv"
    model_src = "models/sistema_kardex_ml.joblib"

    if os.path.exists(hist_src):
        shutil.copy2(hist_src, os.path.join(carpeta_bkp, "kardex_historico_anonimizado.csv"))
    if os.path.exists(model_src):
        shutil.copy2(model_src, os.path.join(carpeta_bkp, "sistema_kardex_ml.joblib"))

    # Mantener solo los últimos N respaldos
    backups = sorted(
        [os.path.join("data", "backups", d) for d in os.listdir("data/backups") if d.startswith("backup_")]
    )
    while len(backups) > max_backups:
        antiguo = backups.pop(0)
        shutil.rmtree(antiguo, ignore_errors=True)

    return carpeta_bkp


def restaurar_ultimo_respaldo():
    """Restaura el respaldo más reciente del histórico de Kardex y del modelo ML."""
    if not os.path.exists("data/backups"):
        return False, "No existen respaldos disponibles para restaurar."

    backups = sorted(
        [os.path.join("data", "backups", d) for d in os.listdir("data/backups") if d.startswith("backup_")]
    )
    if not backups:
        return False, "No existen respaldos disponibles para restaurar."

    ultimo = backups[-1]
    hist_bkp = os.path.join(ultimo, "kardex_historico_anonimizado.csv")
    model_bkp = os.path.join(ultimo, "sistema_kardex_ml.joblib")

    if os.path.exists(hist_bkp):
        shutil.copy2(hist_bkp, "data/processed/kardex_historico_anonimizado.csv")
    if os.path.exists(model_bkp):
        shutil.copy2(model_bkp, "models/sistema_kardex_ml.joblib")

    nombre_bkp = os.path.basename(ultimo)
    shutil.rmtree(ultimo, ignore_errors=True)
    return True, f"Estado restaurado correctamente desde '{nombre_bkp}'."
