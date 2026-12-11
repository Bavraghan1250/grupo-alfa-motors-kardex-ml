import os
import sys
import unittest
import pandas as pd
import openpyxl

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.etl import ejecutar_etl_inicial
from src.features_modelo import construir_features_causales, entrenar_sistema_ml
from src.validacion_backup import validar_archivo_ventas, restaurar_ultimo_respaldo
from src.reporte_diario import procesar_ventas_diarias_ejecutivo
from src.retroalimentacion import ingestar_auditoria_y_reentrenar
from src.graficos_dashboard import generar_figuras_conciliacion


class TestPipelineKardexML(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mov_df, cls.cat_df = ejecutar_etl_inicial("data/raw/Kardex_Repuestos_Motos_Tesis_v2.xlsx")
        cls.artefactos, cls.metricas = entrenar_sistema_ml(cls.mov_df, cls.cat_df)

    def test_01_features_causales_sin_fuga_temporal(self):
        feat_df = construir_features_causales(self.mov_df, self.cat_df)
        primeras_ventas = feat_df.groupby("Cod_producto").first()
        self.assertTrue((primeras_ventas["sku_salida_media_prev"] == 0.0).all())
        self.assertTrue((primeras_ventas["sku_tasa_cruce_prev"] == 0.0).all())

    def test_02_validador_esquema_ventas(self):
        df_malo = pd.DataFrame({"SKU": ["1090-036"], "Cantidad": [-5]})
        ok, avisos, _ = validar_archivo_ventas(df_malo, self.cat_df)
        self.assertFalse(ok)
        self.assertTrue(any("Fecha de movimiento" in m for m in avisos))

        df_bueno = pd.DataFrame({
            "Fecha de movimiento": ["2026-12-11 09:00:00"],
            "Cod_producto": ["1090-036"],
            "Salida": [4]
        })
        ok2, _, df_limpio = validar_archivo_ventas(df_bueno, self.cat_df)
        self.assertTrue(ok2)
        self.assertEqual(len(df_limpio), 1)

    def test_03_deduplicacion_ventas_diarias_y_excel_ejecutivo(self):
        df_dia = pd.DataFrame([
            {"Fecha de movimiento": "2026-12-11 09:15:00", "Cod_producto": "1090-036", "Salida": 6, "Cliente / Origen": "CLI-013"},
            {"Fecha de movimiento": "2026-12-11 10:05:00", "Cod_producto": "1010-010", "Salida": 5, "Cliente / Origen": "CLI-015"},
        ])
        _, ruta_xlsx, _ = procesar_ventas_diarias_ejecutivo(df_dia, "20261211")
        n_despues_1 = len(pd.read_csv("data/processed/kardex_historico_anonimizado.csv"))

        procesar_ventas_diarias_ejecutivo(df_dia, "20261211")
        n_despues_2 = len(pd.read_csv("data/processed/kardex_historico_anonimizado.csv"))
        self.assertEqual(n_despues_1, n_despues_2)

        wb = openpyxl.load_workbook(ruta_xlsx)
        self.assertIn("Alertas_Prioritarias", wb.sheetnames)
        self.assertIn("Todas_Ventas_Dia", wb.sheetnames)

        restaurar_ultimo_respaldo()
        restaurar_ultimo_respaldo()

    def test_04_retroalimentacion_y_reentrenamiento(self):
        primera_venta = self.mov_df[self.mov_df["Tipo de Movimiento"] == "Venta a Cliente"].iloc[0]
        sku_orig = primera_venta["Cod_producto"]
        sku_cruce = "1090-038" if sku_orig != "1090-038" else "1090-036"

        df_aud = pd.DataFrame([{
            "Fecha de movimiento": str(primera_venta["Fecha de movimiento"]),
            "Cod_producto": sku_orig,
            "Cod_Real_Encontrado_En_Cruce": sku_cruce
        }])
        n_act, art_nuevos, met_nuevas = ingestar_auditoria_y_reentrenar(df_aud)
        self.assertGreaterEqual(n_act, 1)
        self.assertIn(sku_cruce, art_nuevos["pares_hist"].get(sku_orig, {}))
        self.assertIn("F1_Score", met_nuevas)

        restaurar_ultimo_respaldo()

    def test_05_generacion_graficos_dashboard(self):
        res_demo = pd.DataFrame({
            "Familia": ["1090", "1010", "1140"],
            "Diferencia (Físico - Kardex)": [0, -5, 3]
        })
        fig1, fig2 = generar_figuras_conciliacion(res_demo)
        self.assertIsNotNone(fig1)
        self.assertIsNotNone(fig2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
