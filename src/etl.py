import pandas as pd


def ejecutar_etl_inicial(ruta_excel: str):
    cat = pd.read_excel(ruta_excel, sheet_name="Conciliacion_300_Productos", skiprows=3).dropna(how="all")
    cat = cat[cat["Cod_producto"].notna() & cat["Cod_producto"].astype(str).str.contains("-")].copy()
    cat["Cod_producto"] = cat["Cod_producto"].astype(str).str.strip()
    cat["Nombre producto"] = cat["Nombre producto"].astype(str).str.strip()
    cat["Familia"] = cat["Cod_producto"].str.split("-").str[0]
    cat["Base_pieza"] = cat["Nombre producto"].apply(
        lambda s: " ".join(str(s).strip().split()[:-1]).upper()
        if len(str(s).strip().split()) > 1
        else str(s).strip().upper()
    )
    cat[["Cod_producto", "Nombre producto", "Familia", "Base_pieza"]].to_csv(
        "data/processed/catalogo_skus.csv", index=False
    )

    mov = pd.read_excel(ruta_excel, sheet_name="Kardex_Movimientos", skiprows=3).dropna(how="all")
    mov["Cod_producto"] = mov["Cod_producto"].astype(str).str.strip()
    mov["Cod_despachado_real"] = mov["Cod_despachado_real"].astype(str).str.strip()
    mov["Nombre producto"] = mov["Nombre producto"].astype(str).str.strip()
    mov["Tipo de Movimiento"] = mov["Tipo de Movimiento"].astype(str).str.strip()
    mov["Fecha de movimiento"] = pd.to_datetime(mov["Fecha de movimiento"], errors="coerce")
    mov["Entrada"] = pd.to_numeric(mov["Entrada"], errors="coerce").fillna(0.0)
    mov["Salida"] = pd.to_numeric(mov["Salida"], errors="coerce").fillna(0.0)
    mov = mov.dropna(subset=["Fecha de movimiento", "Cod_producto"]).sort_values("Fecha de movimiento").reset_index(drop=True)

    mov["id_cliente_anon"] = mov["Cliente / Origen"].fillna("SIN_ORIGEN").apply(
        lambda x: str(x).split("|")[0].strip() if "|" in str(x) else "INTERNO"
    )
    mov["es_cruce_confirmado"] = (mov["Cod_producto"] != mov["Cod_despachado_real"]).astype(int)
    mov = mov.drop(columns=["Cliente / Origen"])
    mov.to_csv("data/processed/kardex_historico_anonimizado.csv", index=False)
    return mov, cat
