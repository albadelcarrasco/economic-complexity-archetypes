import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


N_COMPONENTS = 4
K_CLUSTERS = 4


def run():
    density_all_years = pd.read_csv(
        'data/output/density_matrix.csv',
        index_col=['country_iso3_code', 'year']
    )

    df_final_model = density_all_years.loc[:, (density_all_years != 0).any(axis=0)]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_final_model.values)

    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=K_CLUSTERS, init='k-means++', random_state=42, n_init=50)
    cluster_labels = kmeans.fit_predict(X_pca)

    df_resultados = df_final_model.copy()
    df_resultados['Cluster'] = cluster_labels
    for i in range(N_COMPONENTS):
        df_resultados[f'PC{i+1}'] = X_pca[:, i]

    df_clusters = df_resultados[['Cluster']].reset_index()
    df_clusters.to_csv('data/output/clusters.csv', index=False)
    print(f"Clusters guardados en 'data/output/clusters.csv'")
    print(df_clusters['Cluster'].value_counts().sort_index())

    year_analisis = 2020
    df_year = df_resultados[
        df_resultados.index.get_level_values('year') == year_analisis
    ].copy()
    df_year.index = df_year.index.droplevel('year')

    print(f"\n--- RADIOGRAFÍA DE LOS CLÚSTERES EN {year_analisis} ---")
    cols_pc = [col for col in df_year.columns if col.startswith('PC')]
    for k in range(K_CLUSTERS):
        grupo = df_year[df_year['Cluster'] == k]
        paises = grupo.index.tolist()
        print(f"\n{'='*20} CLUSTER {k} ({len(paises)} países) {'='*20}")
        print(f"Miembros clave: {', '.join(paises[:15])}...")
        promedios = grupo[cols_pc].mean()
        for pc, val in promedios.items():
            print(f"  {pc}: {val:>6.2f}", end=" |")
        print()


if __name__ == "__main__":
    run()
