import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

FEATURES_MODELO = [
    "Salida", "saldo_previo", "ratio_consumo_stock", "familia_id", "sku_id",
    "cli_num", "hora", "dia_semana", "sku_salida_media_prev",
    "sku_salida_std_prev", "ratio_salida_media", "sku_tasa_cruce_prev",
    "freq_sku_7d", "freq_cli_7d"
]


def construir_features_causales(df_mov: pd.DataFrame, df_cat: pd.DataFrame) -> pd.DataFrame:
    df = df_mov.copy()
    df["Fecha de movimiento"] = pd.to_datetime(df["Fecha de movimiento"])
    df = df.sort_values("Fecha de movimiento").reset_index(drop=True)

    df["delta_kardex"] = df["Entrada"] - df["Salida"]
    df["saldo_post"] = df.groupby("Cod_producto")["delta_kardex"].cumsum()
    df["saldo_previo"] = df["saldo_post"] - df["delta_kardex"]

    ventas = df[df["Tipo de Movimiento"] == "Venta a Cliente"].copy().reset_index(drop=True)
    fam_map = {f: i for i, f in enumerate(sorted(df_cat["Familia"].unique()))}
    sku_map = {s: i for i, s in enumerate(sorted(df_cat["Cod_producto"].unique()))}

    ventas["familia_id"] = ventas["Cod_producto"].str.split("-").str[0].map(fam_map).fillna(-1)
    ventas["sku_id"] = ventas["Cod_producto"].map(sku_map).fillna(-1)
    ventas["cli_num"] = ventas["id_cliente_anon"].str.extract(r"(\d+)").fillna(0).astype(int)
    ventas["hora"] = ventas["Fecha de movimiento"].dt.hour
    ventas["dia_semana"] = ventas["Fecha de movimiento"].dt.dayofweek

    grp_sku = ventas.groupby("Cod_producto")["Salida"]
    ventas["sku_salida_media_prev"] = grp_sku.transform(lambda s: s.expanding().mean().shift(1)).fillna(0.0)
    ventas["sku_salida_std_prev"] = grp_sku.transform(lambda s: s.expanding().std().shift(1)).fillna(0.0)
    ventas["ratio_salida_media"] = np.where(
        ventas["sku_salida_media_prev"] > 0, ventas["Salida"] / ventas["sku_salida_media_prev"], 1.0
    )
    ventas["ratio_consumo_stock"] = np.where(
        ventas["saldo_previo"] > 0, ventas["Salida"] / ventas["saldo_previo"], 1.0
    )

    if "es_cruce_confirmado" in ventas.columns:
        grp_cruce = ventas.groupby("Cod_producto")["es_cruce_confirmado"]
        ventas["sku_tasa_cruce_prev"] = grp_cruce.transform(lambda s: s.expanding().mean().shift(1)).fillna(0.0)
    else:
        ventas["sku_tasa_cruce_prev"] = 0.0

    v_idx = ventas.set_index("Fecha de movimiento")
    ventas["freq_sku_7d"] = (
        v_idx.groupby("Cod_producto")["Salida"].transform(lambda s: s.rolling("7D").count() - 1).clip(lower=0.0).values
    )
    ventas["freq_cli_7d"] = (
        v_idx.groupby("cli_num")["Salida"].transform(lambda s: s.rolling("7D").count() - 1).clip(lower=0.0).values
    )
    return ventas


def entrenar_sistema_ml(mov_df: pd.DataFrame, cat_df: pd.DataFrame, fecha_val="2026-09-01", fecha_test="2026-11-01"):
    ventas_feat = construir_features_causales(mov_df, cat_df)
    train_df = ventas_feat[ventas_feat["Fecha de movimiento"] < fecha_val].copy()
    val_df = ventas_feat[(ventas_feat["Fecha de movimiento"] >= fecha_val) & (ventas_feat["Fecha de movimiento"] < fecha_test)].copy()
    test_df = ventas_feat[ventas_feat["Fecha de movimiento"] >= fecha_test].copy()

    scaler = RobustScaler()
    X_train = scaler.fit_transform(train_df[FEATURES_MODELO])
    X_val = scaler.transform(val_df[FEATURES_MODELO])
    X_test = scaler.transform(test_df[FEATURES_MODELO])

    iso = IsolationForest(n_estimators=200, contamination=0.12, random_state=42, n_jobs=-1)
    iso.fit(X_train)
    s_val_iso = -iso.decision_function(X_val)
    s_test_iso = -iso.decision_function(X_test)

    ae = MLPRegressor(hidden_layer_sizes=(24, 12, 24), activation="relu", max_iter=400, random_state=42)
    ae.fit(X_train, X_train)
    e_val_ae = np.mean((X_val - ae.predict(X_val)) ** 2, axis=1)
    e_test_ae = np.mean((X_test - ae.predict(X_test)) ** 2, axis=1)

    p95_iso = float(np.percentile(s_val_iso, 95) + 1e-8)
    p95_ae = float(np.percentile(e_val_ae, 95) + 1e-8)
    score_val = 0.5 * (s_val_iso / p95_iso) + 0.5 * (e_val_ae / p95_ae)
    score_test = 0.5 * (s_test_iso / p95_iso) + 0.5 * (e_test_ae / p95_ae)

    y_val = val_df["es_cruce_confirmado"].values
    y_test = test_df["es_cruce_confirmado"].values

    mejor_q, mejor_f1 = 0.80, -1.0
    for q in np.linspace(0.65, 0.92, 28):
        thr = np.quantile(score_val, q)
        f1_v = f1_score(y_val, (score_val >= thr).astype(int), zero_division=0)
        if f1_v > mejor_f1:
            mejor_f1, mejor_q = f1_v, q

    umbral_optimo = float(np.quantile(score_val, mejor_q))
    pred_test = (score_test >= umbral_optimo).astype(int)

    hist_previo = pd.concat([train_df, val_df], ignore_index=True)
    pares_hist = {}
    for _, r in hist_previo[hist_previo["es_cruce_confirmado"] == 1].iterrows():
        a, b = r["Cod_producto"], r["Cod_despachado_real"]
        if a != b and pd.notna(b) and b != "nan":
            pares_hist.setdefault(a, {})
            pares_hist[a][b] = pares_hist[a].get(b, 0) + 1

    artefactos = {
        "scaler": scaler, "iso": iso, "ae": ae,
        "p95_iso": p95_iso, "p95_ae": p95_ae,
        "umbral_optimo": umbral_optimo, "pares_hist": pares_hist,
        "features": FEATURES_MODELO
    }
    joblib.dump(artefactos, "models/sistema_kardex_ml.joblib")

    tn, fp, fn, tp = confusion_matrix(y_test, pred_test, labels=[0, 1]).ravel()
    metricas = {
        "Ventas_Train": len(train_df), "Ventas_Val": len(val_df), "Ventas_Test": len(test_df),
        "Precision": round(precision_score(y_test, pred_test, zero_division=0), 4),
        "Recall": round(recall_score(y_test, pred_test, zero_division=0), 4),
        "F1_Score": round(f1_score(y_test, pred_test, zero_division=0), 4),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)
    }
    return artefactos, metricas
