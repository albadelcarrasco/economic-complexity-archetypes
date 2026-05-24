import os
import sys
import datetime
import warnings

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
import seaborn as sns
import wbdata
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings('ignore')

import matplotlib
matplotlib.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'legend.title_fontsize': 13,
})

OUTPUT_DIR = 'data/output/'

# ── IDENTIDAD VISUAL DEL TFG ─────────────────────────────────────────────────
# 4 Colores fijos y altamente diferenciados para todo el documento
ARCHETYPE_COLORS = {
    0: '#1a237e', # Azul Oscuro (Núcleo)
    1: '#8e24aa', # Morado (Ind. Alta)
    2: '#fbc02d', # Amarillo (Ind. Media)
    3: '#d32f2f', # Rojo (Transición)
}

ARCHETYPE_LABELS = {
    0: 'Núcleo Industrial Avanzado',
    1: 'Industrialización Alta',
    2: 'Industrialización Media',
    3: 'Transición / Recursos',
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_gdp(countries, min_year, max_year):
    """Descarga PIB per cápita (USD corrientes) del Banco Mundial."""
    try:
        all_wb = wbdata.get_countries()
        try:
            valid_ids = {c.id for c in all_wb}
            iso_to_name = {c.id: c.name for c in all_wb}
        except AttributeError:
            valid_ids = {c['id'] for c in all_wb}
            iso_to_name = {c['id']: c['name'] for c in all_wb}

        valid = [c for c in countries if c in valid_ids]

        try:
            df_gdp = wbdata.get_dataframe(
                {'NY.GDP.PCAP.CD': 'gdp_pc'},
                country=valid,
                date=f"{min_year}:{max_year}",
                parse_dates=False,
            ).reset_index()
        except (TypeError, ValueError):
            start = datetime.datetime(min_year, 1, 1)
            end   = datetime.datetime(max_year, 1, 1)
            df_gdp = wbdata.get_dataframe(
                {'NY.GDP.PCAP.CD': 'gdp_pc'},
                country=valid,
                date=(start, end),
            ).reset_index()

        if 'date' in df_gdp.columns:
            df_gdp['year'] = pd.to_numeric(df_gdp['date'], errors='coerce').astype('Int64')
        elif 'year' in df_gdp.columns:
            df_gdp['year'] = pd.to_numeric(df_gdp['year'], errors='coerce').astype('Int64')

        if df_gdp['country'].isin(valid_ids).mean() > 0.5:
            df_gdp['country_iso3_code'] = df_gdp['country']
        else:
            name_to_iso = {v: k for k, v in iso_to_name.items()}
            df_gdp['country_iso3_code'] = df_gdp['country'].map(name_to_iso)

        df_gdp = (df_gdp[['country_iso3_code', 'year', 'gdp_pc']]
                  .dropna(subset=['country_iso3_code', 'year']))
        df_gdp['year'] = df_gdp['year'].astype(int)
        print(f"  PIB descargado para {df_gdp['country_iso3_code'].nunique()} países.")
        return df_gdp

    except Exception as e:
        print(f"  Advertencia: no se pudo descargar el PIB — {e}")
        return pd.DataFrame(columns=['country_iso3_code', 'year', 'gdp_pc'])

def _rank_clusters_by_gdp(df):
    gdp_summary = (
        df.groupby('Cluster')['gdp_pc']
        .agg(mediana='median', media='mean', n='count')
        .sort_values('mediana', ascending=False)
        .reset_index()
    )
    gdp_summary['rank'] = range(len(gdp_summary))
    cluster_rank = dict(zip(gdp_summary['Cluster'], gdp_summary['rank']))
    return cluster_rank, gdp_summary

def _save_dual_format(path):
    """Guarda la figura en PNG y EPS para LaTeX."""
    plt.savefig(path, dpi=200, bbox_inches='tight', pad_inches=0.05)
    plt.savefig(path.replace('.png', '.eps'), format='eps', bbox_inches='tight', pad_inches=0.05)
    plt.close()
    print(f"  ✓ {os.path.basename(path)} (y .eps)")

def _get_clean_density():
    dm = pd.read_csv('data/output/density_matrix.csv', index_col=['country_iso3_code', 'year'])
    return dm.loc[:, (dm != 0).any(axis=0)]

# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZACIONES ESTANDARIZADAS
# ─────────────────────────────────────────────────────────────────────────────

def _plot_fig1_eigengap(out_path):
    """01 — Magnitud de autovalores y Eigengap."""
    dm = _get_clean_density()
    Xs = StandardScaler().fit_transform(dm.values)
    pca = PCA(n_components=15, random_state=42).fit(Xs)
    ev = pca.explained_variance_
    gaps = np.abs(np.diff(ev))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ax1.plot(range(1, 16), ev, marker='o', color='#2c3e50', lw=2)
    ax1.set_yscale('log')
    ax1.axvline(x=4, color='red', ls='--', label='Corte d=4')
    ax1.set_title('Magnitud de los autovalores (Log)')
    ax1.set_xlabel('Componente Principal')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.bar(range(1, 15), gaps, color='#34495e', alpha=0.7)
    ax2.set_yscale('log')
    ax2.set_title('Tamaño del Eigengap')
    ax2.set_xlabel('Transición k a k+1')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    _save_dual_format(out_path)

def _plot_fig2_silhouette(out_path):
    """02 — Coeficiente de silueta por componentes y clústeres."""
    dm = _get_clean_density()
    Xs = StandardScaler().fit_transform(dm.values)
    results = []
    
    for n_comp in range(2, 7): 
        X_pca = PCA(n_components=n_comp, random_state=42).fit_transform(Xs)
        for k in [3, 4, 5]:
            labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_pca)
            results.append({'n_comp': n_comp, 'k': k, 'score': silhouette_score(X_pca, labels)})
    
    df_res = pd.DataFrame(results)
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_res, x='n_comp', y='score', hue='k', marker='o', palette='viridis')
    plt.title('Validación del Coeficiente de Silueta')
    plt.xlabel('Número de Componentes PCA')
    plt.ylabel('Silhouette Score')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_dual_format(out_path)

def _plot_fig3_heatmap_centroides(df, n_clusters, out_path):
    """03 — Heatmap de centroides con etiquetas coloreadas."""
    dm = _get_clean_density()
    Xs = StandardScaler().fit_transform(dm.values)
    X_pca = PCA(n_components=4, random_state=42).fit_transform(Xs)
    
    dm_idx = dm.reset_index()[['country_iso3_code', 'year']].copy()
    pc_cols = [f'PC{i+1}' for i in range(4)]
    for i, col in enumerate(pc_cols): 
        dm_idx[col] = X_pca[:, i]
    
    df2 = df.merge(dm_idx, on=['country_iso3_code', 'year'], how='left')
    centroids = df2.groupby('rank')[pc_cols].mean().reindex(range(n_clusters))
    
    fig, ax = plt.subplots(figsize=(12, 4))
    abs_max = np.abs(centroids.values).max()
    sns.heatmap(centroids, cmap='RdBu_r', center=0, vmin=-abs_max, vmax=abs_max,
                annot=True, fmt='.2f', linewidths=1.5, linecolor='white', ax=ax)
    
    ax.set_title('Perfil Estructural de los Arquetipos (Centroides PCA)', pad=15)
    ax.set_ylabel('')
    ax.set_xlabel('')

    # Aplicar color a los nombres de las filas
    ax.set_yticks(np.arange(n_clusters)+0.5)
    ax.set_yticklabels([ARCHETYPE_LABELS[i] for i in range(n_clusters)], rotation=0)
    for i, tick_label in enumerate(ax.get_yticklabels()):
        tick_label.set_color(ARCHETYPE_COLORS[i])
        tick_label.set_fontweight('bold')
        
    plt.tight_layout()
    _save_dual_format(out_path)

def _plot_fig4_flujos_2x2(df_sorted, n_clusters, out_path):
    """04 — Panel 2x2 con marcos y títulos coloreados."""
    pivot = df_sorted.pivot(index='country_iso3_code', columns='year', values='rank')
    years = sorted(pivot.columns)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    fig.suptitle('Flujos anuales de entrada y salida por arquetipo', fontsize=18, fontweight='bold', y=0.97)
    
    for r in range(n_clusters):
        ent, sal = [], []
        for i in range(1, len(years)):
            valid = pivot[[years[i-1], years[i]]].dropna()
            ent.append(len(valid[(valid[years[i]] == r) & (valid[years[i-1]] != r)]))
            sal.append(-len(valid[(valid[years[i-1]] == r) & (valid[years[i]] != r)]))
        
        ax = axes[r]
        ax.bar(years[1:], ent, color='#4CAF50', label='Entradas')
        ax.bar(years[1:], sal, color='#EF5350', label='Salidas')
        ax.axhline(0, color='black', lw=0.8)
        
        # Titulo y bordes con el color del arquetipo
        ax.set_title(ARCHETYPE_LABELS[r], fontweight='bold', color=ARCHETYPE_COLORS[r])
        for spine in ax.spines.values():
            spine.set_edgecolor(ARCHETYPE_COLORS[r])
            spine.set_linewidth(1.5)
            
        ax.grid(axis='y', ls='--', alpha=0.3)
        ax.set_xticks(years[1::5])
        ax.tick_params(axis='x', rotation=45)

    patch_ent = mpatches.Patch(color='#4CAF50', label='Entradas')
    patch_sal = mpatches.Patch(color='#EF5350', label='Salidas')
    fig.legend(handles=[patch_ent, patch_sal], loc='lower center', ncol=2, fontsize=12, bbox_to_anchor=(0.5, 0.01), frameon=False)
    
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    plt.subplots_adjust(hspace=0.25, wspace=0.15)
    _save_dual_format(out_path)

def _plot_fig5_transition_matrix(df_sorted, cluster_rank, out_path):
    """05 — Matriz de transición con ejes coloreados."""
    df_sorted['prev_rank'] = df_sorted.groupby('country_iso3_code')['rank'].shift(1)
    trans = df_sorted.dropna(subset=['prev_rank']).copy()
    trans['prev_rank'] = trans['prev_rank'].astype(int)
    n = len(cluster_rank)
    
    matrix = pd.crosstab(trans['prev_rank'], trans['rank'], normalize='index')
    matrix = matrix.reindex(index=range(n), columns=range(n), fill_value=0)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1, linewidths=0.5, ax=ax)
    ax.set_title('Matriz de Transición Anual Promedio', pad=15)
    
    ax.set_xticks(np.arange(n)+0.5)
    ax.set_xticklabels([ARCHETYPE_LABELS[i] for i in range(n)], rotation=30, ha='right')
    ax.set_yticks(np.arange(n)+0.5)
    ax.set_yticklabels([ARCHETYPE_LABELS[i] for i in range(n)], rotation=0)
    
    # Aplicar color a los ejes
    for i, tick_label in enumerate(ax.get_xticklabels()):
        tick_label.set_color(ARCHETYPE_COLORS[i])
        tick_label.set_fontweight('bold')
    for i, tick_label in enumerate(ax.get_yticklabels()):
        tick_label.set_color(ARCHETYPE_COLORS[i])
        tick_label.set_fontweight('bold')

    ax.set_ylabel('Arquetipo origen (año t)')
    ax.set_xlabel('Arquetipo destino (año t+1)')
    plt.tight_layout()
    _save_dual_format(out_path)

def _plot_fig7_productos_arquetipo(df_sorted, n_clusters, out_path, top_n=8):
    """07 — Panel 2x2 con los productos de mayor densidad media por arquetipo."""
    # Cargar datos de densidad y nombres de productos
    dm = pd.read_csv('data/output/density_matrix.csv')
    products = pd.read_csv('data/input/product_hs92.csv')

    # Preparar lookup de nombres: código HS92 4 dígitos → nombre corto
    prod_4 = products[products['product_level'] == 4][['product_hs92_code', 'product_name_short']].copy()
    prod_4['code_str'] = prod_4['product_hs92_code'].astype(str).str.zfill(4)
    prod_lookup = dict(zip(prod_4['code_str'], prod_4['product_name_short']))

    # Traducciones al español de los productos que aparecen en el top por arquetipo
    ES_NAMES = {
        '1601': 'Embutidos y salchichas',
        '3214': 'Masillas y selladores',
        '7008': 'Vidrio aislante multicapa',
        '6806': 'Lanas minerales y aislamientos',
        '4902': 'Periódicos y publicaciones periódicas',
        '3925': 'Artículos de construcción de plástico',
        '8403': 'Calderas de calefacción central',
        '3921': 'Placas y láminas de plástico',
        '2523': 'Cementos',
        '0811': 'Frutas y frutos secos congelados',
        '6203': 'Trajes y pantalones de hombre',
        '7214': 'Barras de hierro forjadas',
        '4407': 'Madera aserrada longitudinalmente',
        '8544': 'Cables eléctricos aislados',
        '4409': 'Madera perfilada',
        '4418': 'Carpintería de madera para obras',
        '0306': 'Crustáceos',
        '6105': 'Camisas de punto para hombre',
        '1211': 'Plantas para perfumería y farmacia',
        '0804': 'Aguacates, piñas, mangos, etc.',
        '6109': 'Camisetas de punto',
        '1207': 'Semillas oleaginosas',
        '6103': 'Trajes de punto para hombre',
        '1701': 'Caña de azúcar y sacarosa',
        '1801': 'Granos de cacao',
        '2709': 'Petróleo crudo',
        '5201': 'Algodón en rama',
        '0303': 'Pescado congelado (excl. filetes)',
        '7108': 'Oro',
        '0901': 'Café',
    }

    # Merge densidad con clústeres rankeados
    merged = dm.merge(
        df_sorted[['country_iso3_code', 'year', 'rank']].drop_duplicates(),
        on=['country_iso3_code', 'year'],
        how='inner'
    )

    product_cols = [c for c in dm.columns if c not in ['country_iso3_code', 'year']]

    # Excluir códigos especiales (XXXX y similares) y productos sin nombre en el lookup
    EXCLUDED_CODES = {'XXXX', 'xxxx', '9999', '9998'}
    valid_cols = [c for c in product_cols if c in prod_lookup and c not in EXCLUDED_CODES]

    # Densidad media por arquetipo
    arch_density = merged.groupby('rank')[valid_cols].mean()

    # Figura única con escala compartida — los colores distinguen el arquetipo
    gap = 1.2  # separador visual entre grupos
    yticks, ynames, ycolors, yvalues = [], [], [], []
    pos = 0
    for rank_val in range(n_clusters):
        if rank_val not in arch_density.index:
            continue
        # Ordenar ascendente para que el producto de mayor densidad quede arriba
        top = arch_density.loc[rank_val].sort_values(ascending=True).tail(top_n)
        for code, val in top.items():
            name = ES_NAMES.get(code, prod_lookup.get(code, code))
            name = name[:42] + '…' if len(name) > 42 else name
            yticks.append(pos)
            ynames.append(name)
            ycolors.append(ARCHETYPE_COLORS[rank_val])
            yvalues.append(val)
            pos += 1
        pos += gap  # espacio entre grupos

    fig, ax = plt.subplots(figsize=(12, 13))
    ax.barh(yticks, yvalues, color=ycolors, alpha=0.88, edgecolor='white', height=0.8)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ynames, fontsize=12)
    ax.set_xlabel('Densidad media', fontsize=14)
    ax.set_title('Productos con mayor densidad media por arquetipo', fontsize=16, fontweight='bold', pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', ls='--', alpha=0.3)

    # Líneas separadoras entre grupos de arquetipos
    group_size = top_n + gap
    for i in range(1, n_clusters):
        sep = i * group_size - gap / 2 - 0.5
        ax.axhline(sep, color='#cccccc', lw=1.0)

    # Leyenda
    patches = [mpatches.Patch(color=ARCHETYPE_COLORS[r], label=ARCHETYPE_LABELS[r], alpha=0.88)
               for r in range(n_clusters)]
    ax.legend(handles=patches, loc='lower right', fontsize=12, frameon=True, framealpha=0.9)

    plt.tight_layout()
    _save_dual_format(out_path)

    # Exportar también CSV para referencia
    result_rows = []
    for rank_val in range(n_clusters):
        if rank_val not in arch_density.index:
            continue
        top = arch_density.loc[rank_val].sort_values(ascending=False).head(top_n)
        for pos, (code, val) in enumerate(top.items(), 1):
            result_rows.append({
                'rank': rank_val,
                'arquetipo': ARCHETYPE_LABELS[rank_val],
                'posicion': pos,
                'codigo_hs92': code,
                'nombre_producto': ES_NAMES.get(code, prod_lookup.get(code, code)),
                'densidad_media': round(val, 4)
            })
    pd.DataFrame(result_rows).to_csv('data/output/productos_por_arquetipo.csv', index=False)
    print("  ✓ productos_por_arquetipo.csv exportado.")


def _plot_fig6_trayectorias_heatmap(df_sorted, n_clusters, out_path):
    """06 — Heatmap de trayectorias para países seleccionados."""
    # Lista de países representativos para el TFG
    selected_countries = {
        'VNM': 'Vietnam', 'IND': 'India', 'CHN': 'China',
        'MYS': 'Malasia', 'THA': 'Tailandia', 'IDN': 'Indonesia',
        'KOR': 'Corea del Sur', 'HKG': 'Hong Kong', 'SGP': 'Singapur',
        'MMR': 'Myanmar', 'GBR': 'Reino Unido', 'AUS': 'Australia',
        'NOR': 'Noruega', 'IRL': 'Irlanda', 'IRN': 'Irán',
        'SAU': 'Arabia Saudí', 'ARE': 'EAU', 'RUS': 'Rusia',
        'GHA': 'Ghana', 'UKR': 'Ucrania', 'MAR': 'Marruecos',
        'BRA': 'Brasil', 'TUN': 'Túnez', 'LCA': 'Santa Lucía',
        'MKD': 'Macedonia del Norte',
    }
    
    # Filtrar y preparar datos
    df_sel = df_sorted[df_sorted['country_iso3_code'].isin(selected_countries.keys())]
    pivot = df_sel.pivot(index='country_iso3_code', columns='year', values='rank')
    
    # Ordenar filas por la complejidad media para que el gráfico sea legible
    mean_rank = pivot.mean(axis=1)
    pivot = pivot.loc[mean_rank.sort_values().index]
    pivot.index = [selected_countries[iso] for iso in pivot.index]
    
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Usar la paleta coherente del TFG
    cmap = ListedColormap([ARCHETYPE_COLORS[i] for i in range(n_clusters)])
    bounds = np.arange(-0.5, n_clusters + 0.5, 1)
    norm = BoundaryNorm(bounds, cmap.N)
    
    # Dibujar el heatmap
    im = ax.imshow(pivot.values, aspect='auto', cmap=cmap, norm=norm, interpolation='none')
    
    # Configurar ejes
    years = pivot.columns.tolist()
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=12)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=12)
    
    # Líneas blancas separadoras para mayor claridad
    for yi in range(len(pivot.index) + 1):
        ax.axhline(yi - 0.5, color='white', lw=0.8)
        
    ax.set_xlabel('Año', fontsize=11)
    ax.set_ylabel('País', fontsize=11)
    ax.set_title('Trayectorias estructurales de países seleccionados (1995-2023)', fontsize=13, pad=15)
    
    # Leyenda personalizada con los nombres y colores correctos
    patches = [mpatches.Patch(color=ARCHETYPE_COLORS[c], label=ARCHETYPE_LABELS[c]) for c in range(n_clusters)]
    ax.legend(handles=patches, loc='upper left', bbox_to_anchor=(1.01, 1),
              title='Arquetipo', title_fontsize=13, fontsize=12, frameon=False)
    
    plt.tight_layout()
    _save_dual_format(out_path)


# ─────────────────────────────────────────────────────────────────────────────
# EJECUCIÓN PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def run():
    print("\n" + "="*60)
    print("  INICIANDO ANÁLISIS DE RESULTADOS Y GENERACIÓN DE GRÁFICOS")
    print("="*60)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    df = pd.read_csv(f'{OUTPUT_DIR}clusters.csv')
    df.columns = [c.strip() for c in df.columns]
    n_clusters = df['Cluster'].nunique()
    min_year, max_year = int(df['year'].min()), int(df['year'].max())
    countries = df['country_iso3_code'].unique().tolist()

    print("\n[1/3] Descargando PIB per cápita del Banco Mundial...")
    df_gdp = _fetch_gdp(countries, min_year, max_year)
    if not df_gdp.empty:
        df = df.merge(df_gdp, on=['country_iso3_code', 'year'], how='left')
        cluster_rank, gdp_summary = _rank_clusters_by_gdp(df.dropna(subset=['gdp_pc']))
        pd.DataFrame({'Cluster': list(cluster_rank.keys()), 'rank': list(cluster_rank.values())}).to_csv(f'{OUTPUT_DIR}cluster_ranks.csv', index=False)
    else:
        df['gdp_pc'] = np.nan
        cluster_rank = {c: c for c in range(n_clusters)}

    df['rank'] = df['Cluster'].map(cluster_rank)
    df['archetype'] = df['rank'].map(ARCHETYPE_LABELS)
    df_sorted = df.sort_values(['country_iso3_code', 'year'])

    print("\n[2/3] Generando gráficos en formato PNG y EPS...")
    _plot_fig1_eigengap(f'{OUTPUT_DIR}01_justificacion_eigengap.png')
    _plot_fig2_silhouette(f'{OUTPUT_DIR}02_silhouette_validation.png')
    _plot_fig3_heatmap_centroides(df, n_clusters, f'{OUTPUT_DIR}03_centroides_arquetipos.png')
    _plot_fig4_flujos_2x2(df_sorted, n_clusters, f'{OUTPUT_DIR}04_flujos_arquetipos_2x2.png')
    _plot_fig5_transition_matrix(df_sorted, cluster_rank, f'{OUTPUT_DIR}05_matriz_transicion.png')
    _plot_fig6_trayectorias_heatmap(df_sorted, n_clusters, f'{OUTPUT_DIR}06_trayectorias_movilidad.png')
    _plot_fig7_productos_arquetipo(df_sorted, n_clusters, f'{OUTPUT_DIR}07_productos_por_arquetipo.png')

    print("\n[3/3] Calculando Falsos Negativos y Positivos...")
    years_with_gdp = df.dropna(subset=['gdp_pc'])['year'].unique()
    year_snap = int(max(years_with_gdp)) if len(years_with_gdp) > 0 else max_year
    df_snap = df[df['year'] == year_snap].copy()

    try:
        df_wld = wbdata.get_dataframe({'NY.GDP.PCAP.CD': 'gdp_pc_wld'}, country=['WLD'], date=f"{year_snap}:{year_snap}", parse_dates=False).reset_index()
        gdp_median = float(df_wld['gdp_pc_wld'].dropna().iloc[0])
    except:
        gdp_median = 13236.7

    df_snap['falso_negativo'] = (df_snap['rank'] <= 1) & (df_snap['gdp_pc'] < gdp_median)
    df_snap['falso_positivo'] = (df_snap['rank'] >= 3) & (df_snap['gdp_pc'] > gdp_median)

    fn = df_snap[df_snap['falso_negativo']].sort_values('gdp_pc')
    fn.to_csv(f'{OUTPUT_DIR}falsos_negativos.csv', index=False)
    print(f"  ✓ falsos_negativos.csv exportado correctamente.")

    fp = df_snap[df_snap['fa