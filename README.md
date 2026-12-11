# Sistema de Machine Learning para la Detección de Descuadre de Inventario en el Almacén del Grupo Alfa Motors S.A.C.

Proyecto de Innovación Tecnológica — Ingeniería de Ciencia de Datos e Inteligencia Artificial (EEST SENATI, 2026).  
**Autores:** Valeria Nutsa Milla Velasquez & Alexander Edwar Martinez Flores.

## Descripción del Sistema
Solución analítica e interfaz web interactiva de ciclo cerrado (*Human-in-the-Loop*) que combina **Isolation Forest** y un **Autoencoder (`MLPRegressor`)** para:
1. Consolidar diariamente las ventas facturadas sobre el historial acumulado del Kardex sin duplicidad.
2. Detectar operaciones con alta probabilidad de cruce de códigos durante el *picking*/*packing* y sugerir los 3 SKU candidatos más cercanos en estante o historial.
3. Exportar el reporte ejecutivo `Reporte_Verificacion_Kardex_YYYYMMDD.xlsx` para verificación física selectiva en almacén.
4. Registrar nuevos cruces hallados en auditoría física o reclamos de post-venta y reentrenar automáticamente el modelo.

## Ejecución Local
~~~bash
pip install -r requirements.txt
python app.py
~~~

## Estructura del Repositorio
~~~text
├── app.py                                     # Interfaz web operativa (Gradio)
├── requirements.txt                           # Dependencias del entorno Python
├── notebooks/
│   └── 01_Pipeline_Kardex_Alertas_Diarias.ipynb
├── src/
│   ├── etl.py                                 # Limpieza, catálogo maestro y anonimización
│   ├── features_modelo.py                     # Ingeniería de características causales y entrenamiento
│   ├── reporte_diario.py                      # Ingesta diaria, scoring y reporte Excel ejecutivo
│   └── retroalimentacion.py                   # Carga de reportes auditados y reentrenamiento
├── data/
│   ├── raw/Kardex_Repuestos_Motos_Tesis_v2.xlsx
│   └── processed/
├── models/sistema_kardex_ml.joblib
└── reports/
~~~
