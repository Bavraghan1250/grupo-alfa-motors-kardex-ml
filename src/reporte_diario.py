import joblib
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from src.features_modelo import construir_features_causales
from src.validacion_backup import validar_archivo_ventas, crear_respaldo_estado


def obtener_candidatos_cruce_v2(sku: str, pares_hist: dict, df_cat: pd.DataFrame, top_k: int = 3) -> str:
    sku_to_nom = df_cat.set_index("Cod_producto")["Nombre producto"].to_dict()
    sku_to_base = df_cat.set_index("Cod_producto")["Base_pieza"].to_dict()
    sku_to_fam = df_cat.set_index("Cod_producto")["Familia"].to_dict()

    def sufijo_num(code: str) -> int:
        try:
            return int(str(code).split("-")[1])
        except Exception:
            return 9999

    num_objetivo = sufijo_num(sku)
    sugerencias = []

    for cand, veces in sorted(pares_hist.get(sku, {}).items(), key=lambda x: -x[1]):
        if cand != sku:
            sugerencias.append(f"{cand} ({sku_to_nom.get(cand, '')} | hist. cruce: {veces})")

    fam = sku_to_fam.get(sku, "")
    base = sku_to_base.get(sku, "")
    cand_fam = df_cat[(df_cat["Familia"] == fam) & (df_cat["Cod_producto"] != sku)].copy()
    cand_fam["misma_base"] = (cand_fam["Base_pieza"] == base).astype(int)
    cand_fam["dist_codigo"] = cand_fam["Cod_producto"].apply(lambda c: abs(sufijo_num(c) - num_objetivo))
    cand_fam = cand_fam.sort_values(["misma_base", "dist_codigo"], ascending=[False, True])

    for _, row in cand_fam.iterrows():
        cand = row["Cod_producto"]
        if not any(s.startswith(cand + " ") for s in sugerencias):
            etiqueta = "pieza similar cercana" if row["misma_base"] == 1 else "misma familia cercana"
            sugerencias.append(f"{cand} ({row['Nombre producto']} | {etiqueta})")

    return " || ".join(sugerencias[:top_k])


def exportar_excel_auditoria_ejecutivo(reporte: pd.DataFrame, fecha_reporte: str, ruta_salida: str):
    wb = openpyxl.Workbook()

    font_titulo = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
    font_subtitulo = Font(name="Calibri", size=10, italic=True, color="E2E8F0")
    font_meta_lbl = Font(name="Calibri", size=10, bold=True, color="1E293B")
    font_meta_val = Font(name="Calibri", size=10, color="0F172A")
    font_header = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_data = Font(name="Calibri", size=10, color="0F172A")
    font_bold = Font(name="Calibri", size=10, bold=True, color="0F172A")

    fill_navy = PatternFill(start_color="0F294A", end_color="0F294A", fill_type="solid")
    fill_slate = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    fill_meta = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    fill_critico = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    fill_alto = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    fill_normal = PatternFill(start_color="ECFDF5", end_color="ECFDF5", fill_type="solid")
    fill_input = PatternFill(start_color="FFFBEB", end_color="FFFBEB", fill_type="solid")

    borde_fino = Side(border_style="thin", color="CBD5E1")
    border_celda = Border(left=borde_fino, right=borde_fino, top=borde_fino, bottom=borde_fino)

    total_ops = len(reporte)
    total_alertas = int((reporte["Nivel_Riesgo"] != "NORMAL").sum())
    fecha_fmt = f"{fecha_reporte[:4]}-{fecha_reporte[4:6]}-{fecha_reporte[6:8]}" if len(fecha_reporte) == 8 else fecha_reporte

    def construir_hoja(ws, df_hoja: pd.DataFrame, titulo_hoja: str):
        num_cols = len(df_hoja.columns)
        last_col = get_column_letter(num_cols)

        ws.merge_cells(f"A1:{last_col}1")
        ws["A1"] = f"GRUPO ALFA MOTORS S.A.C. — {titulo_hoja}"
        ws["A1"].font = font_titulo
        ws["A1"].fill = fill_navy
        ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
        ws.row_dimensions[1].height = 28

        ws.merge_cells(f"A2:{last_col}2")
        ws["A2"] = "ORDEN DE VERIFICACIÓN FÍSICA DE ESTANTERÍA Y CONCILIACIÓN DE KARDEX (MODELO ML DE DETECCIÓN DE CRUCES)"
        ws["A2"].font = font_subtitulo
        ws["A2"].fill = fill_slate
        ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
        ws.row_dimensions[2].height = 20

        ws["A4"] = "Fecha Operativa:"
        ws["B4"] = fecha_fmt
        ws["D4"] = "Ventas Evaluadas:"
        ws["E4"] = total_ops
        ws["G4"] = "Alertas a Auditar:"
        ws["H4"] = total_alertas

        for col_idx in range(1, num_cols + 1):
            c = ws.cell(row=4, column=col_idx)
            c.fill = fill_meta
            c.border = border_celda
            c.font = font_meta_lbl if col_idx in (1, 4, 7) else font_meta_val
            c.alignment = Alignment(vertical="center")
        ws.row_dimensions[4].height = 22

        row_header = 6
        ws.row_dimensions[row_header].height = 28
        for c_idx, col_name in enumerate(df_hoja.columns, start=1):
            cell = ws.cell(row=row_header, column=c_idx, value=col_name)
            cell.font = font_header
            cell.fill = fill_navy
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = border_celda

        for r_offset, (_, row_data) in enumerate(df_hoja.iterrows(), start=1):
            r_num = row_header + r_offset
            ws.row_dimensions[r_num].height = 26
            nivel = str(row_data.get("Nivel_Riesgo", "NORMAL"))

            for c_idx, col_name in enumerate(df_hoja.columns, start=1):
                val = row_data[col_name]
                if isinstance(val, pd.Timestamp):
                    val = val.strftime("%Y-%m-%d %H:%M")
                cell = ws.cell(row=r_num, column=c_idx, value=val)
                cell.font = font_bold if col_name in ("Cod_producto", "Nivel_Riesgo") else font_data
                cell.border = border_celda

                if col_name in ("Verificacion_Fisica_OK (SI/NO)", "Cod_Real_Encontrado_En_Cruce", "Observacion_Almacen"):
                    cell.fill = fill_input
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                elif col_name == "Nivel_Riesgo":
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    if "CRÍTICO" in nivel:
                        cell.fill = fill_critico
                    elif "ALTO" in nivel:
                        cell.fill = fill_alto
                    else:
                        cell.fill = fill_normal
                elif col_name in ("Salida", "Stock_Kardex_Previo", "Score_Riesgo_Cruce"):
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                else:
                    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

        row_firma = row_header + len(df_hoja) + 2
        ws.cell(row=row_firma, column=1, value="Responsable Conteo Físico (Almacén): ___________________________").font = font_meta_lbl
        ws.cell(row=row_firma, column=5, value="V°B° Facturación / Kardex: ___________________________").font = font_meta_lbl
        ws.row_dimensions[row_firma].height = 22

        for c_idx, col_name in enumerate(df_hoja.columns, start=1):
            col_letter = get_column_letter(c_idx)
            max_len = max([len(str(col_name))] + [len(str(v)) for v in df_hoja[col_name].fillna("")])
            ws.column_dimensions[col_letter].width = min(max(max_len + 4, 15), 58)

        ws.freeze_panes = f"A{row_header + 1}"

    df_alertas = reporte[reporte["Nivel_Riesgo"] != "NORMAL"].sort_values("Score_Riesgo_Cruce", ascending=False).copy()
    if df_alertas.empty:
        df_alertas = reporte.head(1).copy()

    construir_hoja(wb.active, df_alertas, "REPORTE DE ALERTAS PRIORITARIAS DE CRUCE")
    wb.active.title = "Alertas_Prioritarias"

    ws_todas = wb.create_sheet(title="Todas_Ventas_Dia")
    construir_hoja(ws_todas, reporte, "CONTROL INTEGRAL DE VENTAS FACTURADAS DEL DÍA")

    wb.save(ruta_salida)


def procesar_ventas_diarias_ejecutivo(df_nuevas_ventas: pd.DataFrame, fecha_reporte: str):
    hist_path = "data/processed/kardex_historico_anonimizado.csv"
    cat_path = "data/processed/catalogo_skus.csv"
    model_path = "models/sistema_kardex_ml.joblib"

    hist_df = pd.read_csv(hist_path)
    hist_df["Fecha de movimiento"] = pd.to_datetime(hist_df["Fecha de movimiento"])
    cat_df = pd.read_csv(cat_path)
    artefactos = joblib.load(model_path)

    es_valido, avisos, nuevas = validar_archivo_ventas(df_nuevas_ventas, cat_df)
    if not es_valido:
        raise ValueError(" | ".join(avisos))

    crear_respaldo_estado(etiqueta="carga_diaria")

    nuevas["Nombre producto"] = nuevas["Cod_producto"].map(
        cat_df.set_index("Cod_producto")["Nombre producto"]
    ).fillna(nuevas.get("Nombre producto", "REPUESTO NO CATALOGADO"))
    nuevas["Tipo de Movimiento"] = "Venta a Cliente"
    nuevas["Entrada"] = 0.0
    if "id_cliente_anon" not in nuevas.columns:
        nuevas["id_cliente_anon"] = nuevas.get("Cliente / Origen", "CLI-NUEVO").apply(
            lambda x: str(x).split("|")[0].strip() if "|" in str(x) else str(x).strip()
        )

    nuevas["Cod_despachado_real"] = nuevas["Cod_producto"]
    nuevas["es_cruce_confirmado"] = 0
    nuevas["es_lote_nuevo"] = 1
    hist_df["es_lote_nuevo"] = 0

    combinado = pd.concat([hist_df, nuevas], ignore_index=True)
    combinado = combinado.drop_duplicates(
        subset=["Fecha de movimiento", "Cod_producto", "Salida", "id_cliente_anon"],
        keep="last"
    ).sort_values("Fecha de movimiento").reset_index(drop=True)

    combinado.drop(columns=["es_lote_nuevo"]).to_csv(hist_path, index=False)

    ventas_feat = construir_features_causales(combinado, cat_df)
    lote_eval = ventas_feat[ventas_feat["es_lote_nuevo"] == 1].copy()

    X_lote = artefactos["scaler"].transform(lote_eval[artefactos["features"]])
    s_iso = -artefactos["iso"].decision_function(X_lote)
    e_ae = np.mean((X_lote - artefactos["ae"].predict(X_lote)) ** 2, axis=1)
    scores = 0.5 * (s_iso / artefactos["p95_iso"]) + 0.5 * (e_ae / artefactos["p95_ae"])
    umbral = artefactos["umbral_optimo"]

    niveles = []
    for sc in scores:
        if sc >= umbral + 0.45:
            niveles.append("CRÍTICO - REVISAR ESTANTE")
        elif sc >= umbral:
            niveles.append("ALTO - VERIFICAR KARDEX")
        else:
            niveles.append("NORMAL")

    reporte = lote_eval[["Fecha de movimiento", "id_cliente_anon", "Cod_producto", "Nombre producto", "Salida", "saldo_previo"]].copy()
    reporte = reporte.rename(columns={"saldo_previo": "Stock_Kardex_Previo"})
    reporte["Stock_Kardex_Previo"] = reporte["Stock_Kardex_Previo"].astype(int)
    reporte["Salida"] = reporte["Salida"].astype(int)
    reporte["Score_Riesgo_Cruce"] = np.round(scores, 4)
    reporte["Nivel_Riesgo"] = niveles
    reporte["Codigos_Posible_Cruce"] = reporte["Cod_producto"].map(
        lambda sku: obtener_candidatos_cruce_v2(sku, artefactos["pares_hist"], cat_df, top_k=3)
    )
    reporte["Verificacion_Fisica_OK (SI/NO)"] = ""
    reporte["Cod_Real_Encontrado_En_Cruce"] = ""
    reporte["Observacion_Almacen"] = ""

    ruta_salida = f"reports/Reporte_Verificacion_Kardex_{fecha_reporte}.xlsx"
    exportar_excel_auditoria_ejecutivo(reporte, fecha_reporte, ruta_salida)
    return reporte, ruta_salida, avisos
