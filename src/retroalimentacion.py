import pandas as pd
from src.features_modelo import entrenar_sistema_ml


def ingestar_auditoria_y_reentrenar(df_auditoria: pd.DataFrame):
    hist_path = "data/processed/kardex_historico_anonimizado.csv"
    cat_path = "data/processed/catalogo_skus.csv"

    hist_df = pd.read_csv(hist_path)
    hist_df["Fecha de movimiento"] = pd.to_datetime(hist_df["Fecha de movimiento"])
    cat_df = pd.read_csv(cat_path)

    aud = df_auditoria.copy()
    aud["Fecha de movimiento"] = pd.to_datetime(aud["Fecha de movimiento"])
    aud["Cod_producto"] = aud["Cod_producto"].astype(str).str.strip()
    aud["Cod_Real_Encontrado_En_Cruce"] = aud["Cod_Real_Encontrado_En_Cruce"].fillna("").astype(str).str.strip()

    actualizados = 0
    for _, r in aud.iterrows():
        cod_real = r["Cod_Real_Encontrado_En_Cruce"]
        if cod_real and cod_real != "nan" and cod_real != r["Cod_producto"]:
            mask = (
                (hist_df["Fecha de movimiento"] == r["Fecha de movimiento"]) &
                (hist_df["Cod_producto"] == r["Cod_producto"])
            )
            if mask.any():
                hist_df.loc[mask, "Cod_despachado_real"] = cod_real
                hist_df.loc[mask, "es_cruce_confirmado"] = 1
                actualizados += int(mask.sum())

    hist_df.to_csv(hist_path, index=False)
    artefactos_nuevos, metricas_nuevas = entrenar_sistema_ml(hist_df, cat_df)
    return actualizados, artefactos_nuevos, metricas_nuevas
