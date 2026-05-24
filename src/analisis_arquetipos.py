import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# -- Configuracion ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLUSTERS_PATH = os.path.join(BASE_DIR, "data", "output", "clusters.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output")

# Etiquetas y colores por rango (0 = mas complejo, 3 = menos complejo)
_RANK_TO_ARCHETYPE = {
    0: "Nucleo Industrial Avanzado",
    1: "Industrializacion Alta",
    2: "Industrializacion Media",
    3: "Transicion / Recursos",
}
_RANK_TO_COLOR = {
    0: "#1f3f7a",  # azul oscuro
    1: "#2196F3",  # azul
    2: "#4CAF50",  # verde
    3: "#FF9800",  # naranja
}

# Construir dicts cluster->etiqueta leyendo cluster_ranks.csv (generado por
# analisis_resultados.py con el ranking real por GDP). Asi el mapeo siempre
# esta sincronizado aunque K-Means reasigne los numeros de cluster.
_ranks_path = os.path.join(BASE_DIR, "data", "output", "cluster_ranks.csv")
_ranks_df = pd.read_csv(_ranks_path)
ARQUETIPOS = {int(row["Cluster"]): _RANK_TO_ARCHETYPE[int(row["rank"])]
              for _, row in _ranks_df.iterrows()}
COLORES    = {int(row["Cluster"]): _RANK_TO_COLOR[int(row["rank"])]
              for _, row in _ranks_df.iterrows()}

# Orden de iteracion: de mayor complejidad (rank 0) a menor (rank 3)
CLUSTER_ORDER = _ranks_df.sort_values("rank")["Cluster"].astype(int).tolist()

YEARS = list(range(1995, 2024))


# -- Helpers ------------------------------------------------------------------

def load_data():
    df = pd.read_csv(CLUSTERS_PATH)
    return df


def get_membership(df, cluster_id):
    """Devuelve dict {anio: set(paises)} para un arquetipo."""
    sub = df[df["Cluster"] == cluster_id]
    return sub.groupby("year")["country_iso3_code"].apply(set).to_dict()


def compute_stats(membership):
    """Calcula permanentes, todos los paises con anios totales, y movimientos."""
    all_years = sorted(membership.keys())
    all_countries = set().union(*membership.values())

    years_in = {c: sum(1 for y in all_years if c in membership[y]) for c in all_countries}
    permanent = {c for c in all_countries if years_in[c] == len(all_years)}

    movements = []
    for i, year in enumerate(all_years[1:], 1):
        prev = membership[all_years[i - 1]]
        curr = membership[year]
        entries = sorted(curr - prev)
        exits = sorted(prev - curr)
        if entries or exits:
            movements.append((year, entries, exits))

    return permanent, all_countries, years_in, movements


# -- Texto de analisis --------------------------------------------------------

def write_report(df):
    lines = []
    lines.append("=" * 70)
    lines.append("  ANALISIS DE MEMBRESIA POR ARQUETIPO  (1995-2023)")
    lines.append("=" * 70)

    for cluster_id in CLUSTER_ORDER:
        nombre = ARQUETIPOS[cluster_id]
        membership = get_membership(df, cluster_id)
        permanent, all_countries, years_in, movements = compute_stats(membership)

        sizes = {y: len(membership[y]) for y in YEARS}
        min_y = min(sizes, key=sizes.get)
        max_y = max(sizes, key=sizes.get)

        lines.append("\n" + "-" * 70)
        lines.append("  {}  (Cluster {})".format(nombre, cluster_id))
        lines.append("-" * 70)
        lines.append("  1995: {} paises  |  2023: {} paises".format(sizes[1995], sizes[2023]))
        lines.append("  Minimo: {} paises en {}".format(sizes[min_y], min_y))
        lines.append("  Maximo: {} paises en {}".format(sizes[max_y], max_y))

        lines.append("\n  PAISES PERMANENTES ({}) - presentes en todos los anios:".format(len(permanent)))
        lines.append("  {}".format(", ".join(sorted(permanent))))

        non_perm = sorted(all_countries - permanent, key=lambda c: -years_in[c])
        lines.append("\n  PAISES CON MEMBRESIA PARCIAL ({}) - ordenados por anios de permanencia:".format(len(non_perm)))
        for c in non_perm:
            lines.append("    {}: {} anio(s)".format(c, years_in[c]))

        lines.append("\n  MOVIMIENTOS ANIO A ANIO:")
        if not movements:
            lines.append("    (ningun movimiento registrado)")
        for year, entries, exits in movements:
            e_str = "ENTRAN: {}".format(", ".join(entries)) if entries else ""
            s_str = "SALEN:  {}".format(", ".join(exits)) if exits else ""
            sep = "  |  " if e_str and s_str else ""
            lines.append("    {}  {}{}{}".format(year, e_str, sep, s_str))

    lines.append("\n" + "=" * 70 + "\n")

    out_path = os.path.join(OUTPUT_DIR, "analisis_arquetipos.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("  -> Informe guardado en: data/output/analisis_arquetipos.txt")


# -- Graficas de flujos netos -------------------------------------------------

def flujos_netos(df, cluster_id):
    """Grafica de barras con entradas, salidas y flujo neto anual por arquetipo."""
    nombre = ARQUETIPOS[cluster_id]
    color = COLORES[cluster_id]
    membership = get_membership(df, cluster_id)
    _, _, _, movements = compute_stats(membership)
    sizes = {y: len(membership[y]) for y in YEARS}

    years_mov = list(range(1996, 2024))
    entradas = []
    salidas = []

    mov_dict = {y: (e, s) for y, e, s in movements}
    for y in years_mov:
        e = len(mov_dict[y][0]) if y in mov_dict else 0
        s = len(mov_dict[y][1]) if y in mov_dict else 0
        entradas.append(e)
        salidas.append(-s)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                    gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle(nombre, fontsize=13, fontweight="bold")

    x = np.arange(len(years_mov))
    width = 0.6

    ax1.bar(x, entradas, width=width, color="#4CAF50", alpha=0.8, label="Entradas")
    ax1.bar(x, salidas,  width=width, color="#f44336", alpha=0.8, label="Salidas")
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(years_mov, rotation=45, fontsize=8)
    ax1.set_ylabel("Numero de paises")
    ax1.set_title("Entradas y salidas anuales", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    max_entry_idx = entradas.index(max(entradas))
    min_salida = min(salidas)
    max_exit_idx = salidas.index(min_salida)
    ax1.annotate(str(years_mov[max_entry_idx]),
                 xy=(max_entry_idx, entradas[max_entry_idx]),
                 xytext=(0, 4), textcoords="offset points",
                 ha="center", fontsize=7, color="#2e7d32", fontweight="bold")
    ax1.annotate(str(years_mov[max_exit_idx]),
                 xy=(max_exit_idx, salidas[max_exit_idx]),
                 xytext=(0, -10), textcoords="offset points",
                 ha="center", fontsize=7, color="#b71c1c", fontweight="bold")

    ax2.plot(YEARS, [sizes[y] for y in YEARS], color=color, linewidth=2,
             marker="o", markersize=3)
    ax2.fill_between(YEARS, [sizes[y] for y in YEARS], alpha=0.15, color=color)
    ax2.set_xticks(range(1995, 2024, 2))
    ax2.set_xticklabels(range(1995, 2024, 2), rotation=45, fontsize=8)
    ax2.set_ylabel("Total paises")
    ax2.set_title("Evolucion del tamano del arquetipo", fontsize=10)
    ax2.grid(linestyle="--", alpha=0.4)

    min_y = min(YEARS, key=lambda y: sizes[y])
    max_y = max(YEARS, key=lambda y: sizes[y])
    ax2.annotate("Min. {} ({})".format(sizes[min_y], min_y),
                 xy=(min_y, sizes[min_y]), xytext=(8, 4),
                 textcoords="offset points", fontsize=7, color="red")
    ax2.annotate("Max. {} ({})".format(sizes[max_y], max_y),
                 xy=(max_y, sizes[max_y]), xytext=(8, -10),
                 textcoords="offset points", fontsize=7, color="#1a237e")

    plt.tight_layout()
    safe_name = nombre.replace(" ", "_").replace("/", "-")
    out_path = os.path.join(OUTPUT_DIR, "flujos_{}.png".format(safe_name))
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  -> Grafica guardada en: data/output/flujos_{}.png".format(safe_name))


# -- Entry point --------------------------------------------------------------

def run():
    print("\n" + "=" * 60)
    print("  PASO 5/5: Analisis de membresia por arquetipo")
    print("=" * 60)

    df = load_data()

    print("  Generando informe de texto...")
    write_report(df)

    print("  Generando graficas de flujos netos...")
    for cid in CLUSTER_ORDER:
        flujos_netos(df, cluster_id=cid)


if __name__ == "__main__":
    run()
