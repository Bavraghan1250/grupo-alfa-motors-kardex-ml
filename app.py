import os
import numpy as np
import pandas as pd
import gradio as gr
from src.etl import ejecutar_etl_inicial
from src.features_modelo import entrenar_sistema_ml
from src.reporte_diario import procesar_ventas_diarias_ejecutivo
from src.retroalimentacion import ingestar_auditoria_y_reentrenar
from src.validacion_backup import restaurar_ultimo_respaldo
from src.graficos_dashboard import generar_figuras_conciliacion


def inicializar_si_no_existe():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("data/backups", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    if not os.path.exists("data/processed/kardex_historico_anonimizado.csv") or not os.path.exists("models/sistema_kardex_ml.joblib"):
        mov_df, cat_df = ejecutar_etl_inicial("data/raw/Kardex_Repuestos_Motos_Tesis_v2.xlsx")
        entrenar_sistema_ml(mov_df, cat_df)


inicializar_si_no_existe()


def construir_html_kpis(ventas_dia: int, alertas_dia: int, hist_total: int, eri_pct: float) -> str:
    pct_alerta = round((alertas_dia / ventas_dia) * 100, 1) if ventas_dia > 0 else 0.0
    color_alerta = "#DC2626" if alertas_dia > 0 else "#059669"
    return f"""
    <div style="display:grid; grid-template-columns:repeat(4, 1fr); gap:12px; margin:10px 0;">
        <div style="background:#F8FAFC; border:1px solid #CBD5E1; border-left:5px solid #1E3A8A; border-radius:8px; padding:12px;">
            <div style="font-size:12px; color:#475569; font-weight:600;">VENTAS DEL DÍA EVALUADAS</div>
            <div style="font-size:24px; font-weight:800; color:#0F172A; margin-top:4px;">{ventas_dia}</div>
            <div style="font-size:11px; color:#64748B;">Sumadas al histórico acumulado</div>
        </div>
        <div style="background:#FEF2F2; border:1px solid #FECACA; border-left:5px solid {color_alerta}; border-radius:8px; padding:12px;">
            <div style="font-size:12px; color:#991B1B; font-weight:600;">ALERTAS PARA CONTEO FÍSICO</div>
            <div style="font-size:24px; font-weight:800; color:{color_alerta}; margin-top:4px;">{alertas_dia} <span style="font-size:14px;">({pct_alerta}%)</span></div>
            <div style="font-size:11px; color:#7F1D1D;">Prioridad de revisión en estantería</div>
        </div>
        <div style="background:#F8FAFC; border:1px solid #CBD5E1; border-left:5px solid #0284C7; border-radius:8px; padding:12px;">
            <div style="font-size:12px; color:#475569; font-weight:600;">MOVIMIENTOS EN KARDEX ACUMULADO</div>
            <div style="font-size:24px; font-weight:800; color:#0F172A; margin-top:4px;">{hist_total:,}</div>
            <div style="font-size:11px; color:#64748B;">Base histórica consolidada</div>
        </div>
        <div style="background:#F0FDF4; border:1px solid #BBF7D0; border-left:5px solid #16A34A; border-radius:8px; padding:12px;">
            <div style="font-size:12px; color:#166534; font-weight:600;">EXACTITUD DE INVENTARIO (ERI)</div>
            <div style="font-size:24px; font-weight:800; color:#15803D; margin-top:4px;">{eri_pct}%</div>
            <div style="font-size:11px; color:#166534;">Catálogo activo: 300 SKUs</div>
        </div>
    </div>
    """


def calcular_eri_actual() -> float:
    hist = pd.read_csv("data/processed/kardex_historico_anonimizado.csv")
    cat = pd.read_csv("data/processed/catalogo_skus.csv")
    k_in = hist.groupby("Cod_producto")["Entrada"].sum()
    k_out = hist.groupby("Cod_producto")["Salida"].sum()
    f_out = hist.groupby("Cod_despachado_real")["Salida"].sum()
    diff = (cat["Cod_producto"].map(k_in).fillna(0) - cat["Cod_producto"].map(f_out).fillna(0)) - (
        cat["Cod_producto"].map(k_in).fillna(0) - cat["Cod_producto"].map(k_out).fillna(0)
    )
    return round((diff == 0).mean() * 100, 2)


def obtener_df_ejemplo_hoy(fecha_str: str) -> pd.DataFrame:
    f_iso = f"{fecha_str[:4]}-{fecha_str[4:6]}-{fecha_str[6:8]}" if len(fecha_str) == 8 else "2026-12-11"
    return pd.DataFrame([
        {"Fecha de movimiento": f"{f_iso} 09:15:00", "Cod_producto": "1090-036", "Salida": 6, "Cliente / Origen": "CLI-013 | Distribuidora Vial Motos SRL"},
        {"Fecha de movimiento": f"{f_iso} 10:05:00", "Cod_producto": "1010-010", "Salida": 5, "Cliente / Origen": "CLI-015 | Grupo Automotriz Pacífico SAC"},
        {"Fecha de movimiento": f"{f_iso} 11:20:00", "Cod_producto": "1140-039", "Salida": 3, "Cliente / Origen": "CLI-009 | Centro Técnico MotoGP Lima"},
        {"Fecha de movimiento": f"{f_iso} 14:10:00", "Cod_producto": "1190-039", "Salida": 4, "Cliente / Origen": "CLI-019 | Abastecedora del Centro"},
        {"Fecha de movimiento": f"{f_iso} 15:45:00", "Cod_producto": "1250-047", "Salida": 7, "Cliente / Origen": "CLI-005 | Importaciones Biker Peru SAC"},
        {"Fecha de movimiento": f"{f_iso} 16:30:00", "Cod_producto": "1030-029", "Salida": 4, "Cliente / Origen": "CLI-013 | Distribuidora Vial Motos SRL"},
        {"Fecha de movimiento": f"{f_iso} 17:10:00", "Cod_producto": "1260-003", "Salida": 5, "Cliente / Origen": "CLI-001 | MotoRepuestos El Rápido SAC"},
    ])


def descargar_plantilla_vacia(fecha_str: str):
    fecha_limpia = fecha_str.strip().replace("-", "") if fecha_str.strip() else "20261211"
    ruta = f"reports/Plantilla_Ventas_Diarias_{fecha_limpia}.xlsx"
    obtener_df_ejemplo_hoy(fecha_limpia).to_excel(ruta, index=False)
    return ruta


def ejecutar_flujo_diario(df_in: pd.DataFrame, fecha_str: str):
    fecha_limpia = fecha_str.strip().replace("-", "") if fecha_str.strip() else "20261211"
    hist_total_prev = len(pd.read_csv("data/processed/kardex_historico_anonimizado.csv"))
    eri_prev = calcular_eri_actual()

    try:
        reporte, ruta_salida, avisos = procesar_ventas_diarias_ejecutivo(df_in, fecha_limpia)
    except ValueError as err:
        return (
            construir_html_kpis(0, 0, hist_total_prev, eri_prev),
            f"❌ Error de validación en archivo: {err}",
            pd.DataFrame(),
            None
        )

    total_ventas = len(reporte)
    total_alertas = int((reporte["Nivel_Riesgo"] != "NORMAL").sum())
    hist_total = len(pd.read_csv("data/processed/kardex_historico_anonimizado.csv"))
    eri_actual = calcular_eri_actual()

    html_kpi = construir_html_kpis(total_ventas, total_alertas, hist_total, eri_actual)
    nota_avisos = f" | Notas: {' ; '.join(avisos)}" if avisos else ""
    mensaje = (
        f"✅ Reporte diario '{ruta_salida}' generado con éxito (respaldo automático guardado). "
        f"Se detectaron {total_alertas} operaciones con riesgo de cruce para conteo físico inmediato.{nota_avisos}"
    )
    cols_vista = [
        "Fecha de movimiento", "id_cliente_anon", "Cod_producto", "Nombre producto",
        "Salida", "Stock_Kardex_Previo", "Score_Riesgo_Cruce", "Nivel_Riesgo", "Codigos_Posible_Cruce"
    ]
    reporte_ordenado = reporte.sort_values("Score_Riesgo_Cruce", ascending=False)
    return html_kpi, mensaje, reporte_ordenado[cols_vista], ruta_salida


def ui_procesar_archivo_subido(archivo, fecha_str):
    if archivo is None:
        hist_total = len(pd.read_csv("data/processed/kardex_historico_anonimizado.csv"))
        eri_actual = calcular_eri_actual()
        return (
            construir_html_kpis(0, 0, hist_total, eri_actual),
            "⚠️ No se detectó ningún archivo cargado. Sube un Excel/CSV o usa el botón de Demo Rápida (1 Clic).",
            pd.DataFrame(),
            None
        )
    ruta = archivo if isinstance(archivo, str) else getattr(archivo, "name", None)
    df_in = pd.read_csv(ruta) if ruta.endswith(".csv") else pd.read_excel(ruta)
    return ejecutar_flujo_diario(df_in, fecha_str)


def ui_demo_rapida_hoy(fecha_str):
    fecha_limpia = fecha_str.strip().replace("-", "") if fecha_str.strip() else "20261211"
    return ejecutar_flujo_diario(obtener_df_ejemplo_hoy(fecha_limpia), fecha_limpia)


def ui_deshacer_ultimo_cambio():
    ok, msg = restaurar_ultimo_respaldo()
    hist_total = len(pd.read_csv("data/processed/kardex_historico_anonimizado.csv"))
    eri_actual = calcular_eri_actual()
    prefijo = "↩️ " if ok else "⚠️ "
    return construir_html_kpis(0, 0, hist_total, eri_actual), f"{prefijo}{msg}", pd.DataFrame(), None


def ui_subir_reporte_auditoria(archivo_aud):
    if archivo_aud is None:
        return "⚠️ Sube el archivo Excel devuelto por Almacén con la columna 'Cod_Real_Encontrado_En_Cruce' completada."
    ruta = archivo_aud if isinstance(archivo_aud, str) else getattr(archivo_aud, "name", None)
    if ruta.endswith(".csv"):
        df_aud = pd.read_csv(ruta)
    else:
        xls = pd.ExcelFile(ruta)
        hoja = "Todas_Ventas_Dia" if "Todas_Ventas_Dia" in xls.sheet_names else xls.sheet_names[0]
        df_test = pd.read_excel(xls, sheet_name=hoja, nrows=8)
        skip = 5 if "GRUPO ALFA MOTORS" in str(df_test.columns[0]) else 0
        df_aud = pd.read_excel(xls, sheet_name=hoja, skiprows=skip)

    try:
        n_act, _, met_nuevas = ingestar_auditoria_y_reentrenar(df_aud)
    except ValueError as err:
        return f"❌ Error de formato en archivo de auditoría: {err}"

    return (
        f"✅ Retroalimentación por lote completada (respaldo automático guardado).\n"
        f"• Cruces reales confirmados incorporados: {n_act}\n"
        f"• Algoritmos reentrenados: Isolation Forest + Autoencoder\n"
        f"• Métricas actuales en Test -> Precision: {met_nuevas['Precision']} | Recall: {met_nuevas['Recall']} | F1-Score: {met_nuevas['F1_Score']}"
    )


def ui_registrar_cruce_manual(fecha_mov, sku_fact_label, sku_real_label):
    if not fecha_mov.strip() or not sku_fact_label or not sku_real_label:
        return "⚠️ Selecciona el SKU Facturado, el SKU Real Despachado e indica la Fecha/Hora del movimiento."
    sku_fact = sku_fact_label.split(" | ")[0].strip()
    sku_real = sku_real_label.split(" | ")[0].strip()
    if sku_fact == sku_real:
        return "⚠️ El SKU Facturado y el SKU Real Despachado son iguales; no existe cruce que registrar."

    df_manual = pd.DataFrame([{
        "Fecha de movimiento": fecha_mov.strip(),
        "Cod_producto": sku_fact,
        "Cod_Real_Encontrado_En_Cruce": sku_real
    }])
    n_act, art_nuevos, met_nuevas = ingestar_auditoria_y_reentrenar(df_manual)
    pares = art_nuevos["pares_hist"].get(sku_fact, {})
    return (
        f"✅ Nuevo par de cruce aprendido por el sistema (filas actualizadas: {n_act}).\n"
        f"• Par registrado: Facturado [{sku_fact}] ↔ Despachado Físico [{sku_real}]\n"
        f"• Historial acumulado para {sku_fact}: {pares}\n"
        f"• Métricas tras reentrenamiento -> Precision: {met_nuevas['Precision']} | Recall: {met_nuevas['Recall']} | F1-Score: {met_nuevas['F1_Score']}"
    )


def ui_deshacer_reentrenamiento():
    ok, msg = restaurar_ultimo_respaldo()
    return f"↩️ {msg}" if ok else f"⚠️ {msg}"


def ui_estado_conciliacion(filtro_estado, texto_busqueda):
    hist = pd.read_csv("data/processed/kardex_historico_anonimizado.csv")
    cat = pd.read_csv("data/processed/catalogo_skus.csv")
    k_in = hist.groupby("Cod_producto")["Entrada"].sum()
    k_out = hist.groupby("Cod_producto")["Salida"].sum()
    f_out = hist.groupby("Cod_despachado_real")["Salida"].sum()

    res = cat[["Cod_producto", "Nombre producto", "Familia"]].copy()
    res["Stock_Kardex"] = (res["Cod_producto"].map(k_in).fillna(0) - res["Cod_producto"].map(k_out).fillna(0)).astype(int)
    res["Stock_Fisico_Real"] = (res["Cod_producto"].map(k_in).fillna(0) - res["Cod_producto"].map(f_out).fillna(0)).astype(int)
    res["Diferencia (Físico - Kardex)"] = res["Stock_Fisico_Real"] - res["Stock_Kardex"]
    res["Estado_Inventario"] = np.where(
        res["Diferencia (Físico - Kardex)"] == 0, "Cuadrado",
        np.where(res["Diferencia (Físico - Kardex)"] < 0, "Faltante Físico (Kardex inflado)", "Sobrante Físico (Kardex subestimado)")
    )

    cuadrados = int((res["Diferencia (Físico - Kardex)"] == 0).sum())
    faltantes = int((res["Diferencia (Físico - Kardex)"] < 0).sum())
    sobrantes = int((res["Diferencia (Físico - Kardex)"] > 0).sum())
    eri = round((cuadrados / len(res)) * 100, 2)

    html_kpi_eri = f"""
    <div style="display:grid; grid-template-columns:repeat(4, 1fr); gap:12px; margin:10px 0;">
        <div style="background:#F0FDF4; border:1px solid #BBF7D0; border-left:5px solid #16A34A; border-radius:8px; padding:12px;">
            <div style="font-size:12px; color:#166534; font-weight:600;">EXACTITUD DE INVENTARIO (ERI)</div>
            <div style="font-size:24px; font-weight:800; color:#15803D;">{eri}%</div>
            <div style="font-size:11px; color:#166534;">Sobre 300 SKUs del catálogo</div>
        </div>
        <div style="background:#EFF6FF; border:1px solid #BFDBFE; border-left:5px solid #2563EB; border-radius:8px; padding:12px;">
            <div style="font-size:12px; color:#1E40AF; font-weight:600;">SKUs CUADRADOS</div>
            <div style="font-size:24px; font-weight:800; color:#1D4ED8;">{cuadrados}</div>
            <div style="font-size:11px; color:#1E3A8A;">Físico = Kardex ERP</div>
        </div>
        <div style="background:#FEF2F2; border:1px solid #FECACA; border-left:5px solid #DC2626; border-radius:8px; padding:12px;">
            <div style="font-size:12px; color:#991B1B; font-weight:600;">FALTANTE FÍSICO (STOCK FANTASMA)</div>
            <div style="font-size:24px; font-weight:800; color:#DC2626;">{faltantes}</div>
            <div style="font-size:11px; color:#7F1D1D;">Kardex muestra stock inexistente</div>
        </div>
        <div style="background:#FFFBEB; border:1px solid #FDE68A; border-left:5px solid #D97706; border-radius:8px; padding:12px;">
            <div style="font-size:12px; color:#92400E; font-weight:600;">SOBRANTE FÍSICO</div>
            <div style="font-size:24px; font-weight:800; color:#B45309;">{sobrantes}</div>
            <div style="font-size:11px; color:#78350F;">Mercadería no descargada en sistema</div>
        </div>
    </div>
    """

    fig_estado, fig_familias = generar_figuras_conciliacion(res)

    vista = res.copy()
    if filtro_estado == "Solo con Descuadre (Faltante o Sobrante)":
        vista = vista[vista["Diferencia (Físico - Kardex)"] != 0]
    elif filtro_estado == "Faltante Físico (Kardex inflado)":
        vista = vista[vista["Diferencia (Físico - Kardex)"] < 0]
    elif filtro_estado == "Sobrante Físico (Kardex subestimado)":
        vista = vista[vista["Diferencia (Físico - Kardex)"] > 0]
    elif filtro_estado == "Cuadrado":
        vista = vista[vista["Diferencia (Físico - Kardex)"] == 0]

    if texto_busqueda and texto_busqueda.strip():
        q = texto_busqueda.strip().lower()
        vista = vista[
            vista["Cod_producto"].str.lower().str.contains(q) |
            vista["Nombre producto"].str.lower().str.contains(q)
        ]

    vista = vista.sort_values("Diferencia (Físico - Kardex)")
    ruta_conciliacion = "reports/Conciliacion_300_SKUs_Actualizada.xlsx"
    res.to_excel(ruta_conciliacion, index=False)
    return html_kpi_eri, fig_estado, fig_familias, vista, ruta_conciliacion


_cat_opciones = pd.read_csv("data/processed/catalogo_skus.csv")
LISTA_SKUS_UI = [f"{r['Cod_producto']} | {r['Nombre producto']}" for _, r in _cat_opciones.iterrows()]

with gr.Blocks(title="Grupo Alfa Motors S.A.C. — Sistema ML Auditoría Kardex v2.0") as demo:
    gr.HTML("""
    <div style="background: linear-gradient(90deg, #0F294A 0%, #1E3A8A 100%); color: white; padding: 18px 24px; border-radius: 10px; margin-bottom: 12px;">
        <div style="font-size: 12px; letter-spacing: 1px; text-transform: uppercase; color: #93C5FD; font-weight: 700;">
            GRUPO ALFA MOTORS S.A.C. • GESTIÓN DE INVENTARIOS Y FACTURACIÓN (v2.0)
        </div>
        <h1 style="margin: 4px 0; font-size: 22px; color: #FFFFFF;">
            Sistema Inteligente de Alertas Diarias y Verificación Física de Kardex
        </h1>
        <div style="font-size: 13px; color: #E2E8F0;">
            Detección preventiva de cruces de repuestos en picking/packing mediante Machine Learning (Isolation Forest + Autoencoder)
        </div>
    </div>
    """)

    with gr.Tab("1. Operación Diaria y Reporte de Auditoría Física"):
        with gr.Row():
            with gr.Column(scale=2):
                archivo_ventas = gr.File(label="Paso 1: Subir Ventas Diarias del ERP (.xlsx o .csv)", file_types=[".xlsx", ".csv"])
            with gr.Column(scale=1):
                fecha_rep = gr.Textbox(label="Fecha de Operación (YYYYMMDD)", value="20261211")
                btn_plantilla = gr.Button("📄 Descargar Plantilla Excel de Ventas", size="sm")
                archivo_plantilla_out = gr.File(label="Plantilla Descargable", height=65)
        with gr.Row():
            btn_procesar = gr.Button("📊 Procesar Archivo Subido y Generar Reporte Kardex", variant="primary")
            btn_demo_1clic = gr.Button("⚡ Ejecutar Demo Rápida con Ventas de Hoy (1 Clic)", variant="secondary")
            btn_deshacer_dia = gr.Button("↩️ Deshacer Última Carga", variant="stop")

        kpi_panel_dia = gr.HTML(value=construir_html_kpis(0, 0, len(pd.read_csv("data/processed/kardex_historico_anonimizado.csv")), calcular_eri_actual()))
        txt_estado_dia = gr.Textbox(label="Estado del Proceso y Validación", value="Listo para evaluar ventas diarias.", lines=2, interactive=False)
        archivo_reporte_out = gr.File(label="📥 DESCARGAR REPORTE EXCEL EJECUTIVO PARA ALMACÉN")
        tabla_alertas = gr.Dataframe(label="Vista Previa de Alertas Prioritarias de Cruce de Mercadería", interactive=False, wrap=True)

        btn_plantilla.click(fn=descargar_plantilla_vacia, inputs=fecha_rep, outputs=archivo_plantilla_out)
        btn_procesar.click(fn=ui_procesar_archivo_subido, inputs=[archivo_ventas, fecha_rep], outputs=[kpi_panel_dia, txt_estado_dia, tabla_alertas, archivo_reporte_out])
        btn_demo_1clic.click(fn=ui_demo_rapida_hoy, inputs=fecha_rep, outputs=[kpi_panel_dia, txt_estado_dia, tabla_alertas, archivo_reporte_out])
        btn_deshacer_dia.click(fn=ui_deshacer_ultimo_cambio, inputs=None, outputs=[kpi_panel_dia, txt_estado_dia, tabla_alertas, archivo_reporte_out])

    with gr.Tab("2. Registrar Nuevos Cruces Hallados (Aprendizaje Continuo)"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Opción A: Subir Reporte Excel Auditado por Almacén")
                archivo_aud = gr.File(label="Subir Reporte_Verificacion_Kardex completado (.xlsx o .csv)", file_types=[".xlsx", ".csv"])
                btn_aud_lote = gr.Button("🔄 Incorporar Auditoría Física y Reentrenar ML", variant="primary")
                txt_res_lote = gr.Textbox(label="Resultado de Retroalimentación por Lote", lines=5, interactive=False)
            with gr.Column():
                gr.Markdown("### Opción B: Registro Rápido de un Cruce Individual")
                in_fecha = gr.Textbox(label="Fecha y Hora exacta del despacho (YYYY-MM-DD HH:MM:SS)", value="2026-12-11 09:15:00")
                in_sku_fact = gr.Dropdown(choices=LISTA_SKUS_UI, label="1. Código SKU Facturado en Sistema", value="1090-036 | Discos de Embrague GN125", filterable=True)
                in_sku_real = gr.Dropdown(choices=LISTA_SKUS_UI, label="2. Código SKU Realmente Entregado en Físico", value="1090-038 | Discos de Embrague GSX150", filterable=True)
                with gr.Row():
                    btn_aud_manual = gr.Button("✅ Registrar Nuevo Par Cruzado y Reentrenar", variant="primary")
                    btn_deshacer_ml = gr.Button("↩️ Deshacer Último Reentrenamiento", variant="stop")
                txt_res_manual = gr.Textbox(label="Confirmación de Aprendizaje del Modelo", lines=5, interactive=False)

        btn_aud_lote.click(fn=ui_subir_reporte_auditoria, inputs=archivo_aud, outputs=txt_res_lote)
        btn_aud_manual.click(fn=ui_registrar_cruce_manual, inputs=[in_fecha, in_sku_fact, in_sku_real], outputs=txt_res_manual)
        btn_deshacer_ml.click(fn=ui_deshacer_reentrenamiento, inputs=None, outputs=txt_res_manual)

    with gr.Tab("3. Tablero de Conciliación Kardex vs. Físico (300 SKUs)"):
        with gr.Row():
            filtro_est = gr.Dropdown(
                choices=["Solo con Descuadre (Faltante o Sobrante)", "Faltante Físico (Kardex inflado)", "Sobrante Físico (Kardex subestimado)", "Cuadrado", "Todos los 300 SKUs"],
                value="Solo con Descuadre (Faltante o Sobrante)", label="Filtrar por Estado de Inventario"
            )
            busqueda_sku = gr.Textbox(label="Buscar por Código SKU o Nombre de Repuesto", placeholder="Ej. 1090-036 o Filtro de Aceite...")
            btn_actualizar_eri = gr.Button("🔍 Actualizar Conciliación y Gráficos", variant="primary")

        kpi_panel_eri = gr.HTML()
        with gr.Row():
            plot_estado_eri = gr.Plot(label="Distribución de Exactitud (300 SKUs)")
            plot_top_familias = gr.Plot(label="Familias con Mayor Descuadre Acumulado")

        archivo_conciliacion_out = gr.File(label="📥 Descargar Tabla Completa de Conciliación (Excel)")
        tabla_descuadres = gr.Dataframe(label="Detalle de Inventario por SKU", interactive=False, wrap=True)

        btn_actualizar_eri.click(
            fn=ui_estado_conciliacion,
            inputs=[filtro_est, busqueda_sku],
            outputs=[kpi_panel_eri, plot_estado_eri, plot_top_familias, tabla_descuadres, archivo_conciliacion_out]
        )
        demo.load(
            fn=ui_estado_conciliacion,
            inputs=[filtro_est, busqueda_sku],
            outputs=[kpi_panel_eri, plot_estado_eri, plot_top_familias, tabla_descuadres, archivo_conciliacion_out]
        )

if __name__ == "__main__":
    demo.launch(share=False)
