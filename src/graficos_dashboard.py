import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generar_figuras_conciliacion(res_df: pd.DataFrame):
    """
    Genera 2 figuras ejecutivas para el tablero de conciliación:
    1) Distribución del estado de inventario de los 300 SKUs (ERI).
    2) Top 10 familias de repuestos con mayor volumen de descuadre físico acumulado.
    """
    plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8})

    # --- Figura 1: Estado de los 300 SKUs ---
    fig1, ax1 = plt.subplots(figsize=(6.2, 3.8), dpi=120)
    cuadrados = int((res_df["Diferencia (Físico - Kardex)"] == 0).sum())
    faltantes = int((res_df["Diferencia (Físico - Kardex)"] < 0).sum())
    sobrantes = int((res_df["Diferencia (Físico - Kardex)"] > 0).sum())
    total = max(len(res_df), 1)
    eri = round((cuadrados / total) * 100, 1)

    categorias = ["Cuadrado\n(Físico = Kardex)", "Faltante Físico\n(Kardex Inflado)", "Sobrante Físico\n(Subestimado)"]
    valores = [cuadrados, faltantes, sobrantes]
    colores = ["#16A34A", "#DC2626", "#D97706"]

    bars = ax1.bar(categorias, valores, color=colores, width=0.52, edgecolor="none", zorder=3)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.set_ylim(0, max(valores + [10]) * 1.24)
    ax1.set_ylabel("Cantidad de SKUs", fontsize=9.5, color="#334155", fontweight="bold")
    ax1.set_title(f"Estado de Exactitud de Inventario (ERI Global: {eri}%)", fontsize=11, color="#0F294A", fontweight="bold", pad=12)
    ax1.tick_params(axis="both", labelsize=9, colors="#1E293B")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, val in zip(bars, valores):
        pct = round((val / total) * 100, 1)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(valores) * 0.03,
            f"{val} SKUs\n({pct}%)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A"
        )

    fig1.tight_layout()

    # --- Figura 2: Top 10 Familias con Mayor Descuadre Absoluto ---
    fig2, ax2 = plt.subplots(figsize=(6.4, 3.8), dpi=120)
    fam_grp = (
        res_df.assign(Descuadre_Abs=res_df["Diferencia (Físico - Kardex)"].abs())
        .groupby("Familia", as_index=False)["Descuadre_Abs"]
        .sum()
        .sort_values("Descuadre_Abs", ascending=True)
        .tail(10)
    )

    if fam_grp["Descuadre_Abs"].sum() == 0:
        ax2.text(0.5, 0.5, "Sin descuadres activos en el catálogo", ha="center", va="center", fontsize=11, color="#16A34A")
        ax2.axis("off")
    else:
        bars2 = ax2.barh(fam_grp["Familia"].astype(str), fam_grp["Descuadre_Abs"], color="#1E3A8A", height=0.62, zorder=3)
        ax2.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
        ax2.set_xlim(0, fam_grp["Descuadre_Abs"].max() * 1.18)
        ax2.set_xlabel("Unidades Totales Descuadradas (|Físico - Kardex|)", fontsize=9, color="#334155", fontweight="bold")
        ax2.set_ylabel("Familia SKU", fontsize=9.5, color="#334155", fontweight="bold")
        ax2.set_title("Top 10 Familias Prioritarias para Conteo Cíclico", fontsize=11, color="#0F294A", fontweight="bold", pad=12)
        ax2.tick_params(axis="both", labelsize=9, colors="#1E293B")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        for bar, val in zip(bars2, fam_grp["Descuadre_Abs"]):
            ax2.text(
                val + fam_grp["Descuadre_Abs"].max() * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{int(val)} und.",
                va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F172A"
            )

    fig2.tight_layout()
    return fig1, fig2
