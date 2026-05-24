import pandas as pd
import numpy as np


def run():
    df_TFG = pd.read_csv('data/output/dataset_final.csv',
                         dtype={'product_hs92_code': str},
                         low_memory=False)
    df_TFG['X_c'] = df_TFG.groupby(['country_iso3_code', 'year'], observed=True)['export_value'].transform('sum')
    df_TFG['X_wp'] = df_TFG.groupby(['product_hs92_code', 'year'], observed=True)['export_value'].transform('sum')
    df_TFG['X_w'] = df_TFG.groupby(['year'], observed=True)['export_value'].transform('sum')

    df_TFG['RCA'] = (df_TFG['export_value'] / df_TFG['X_c']) / (df_TFG['X_wp'] / df_TFG['X_w'])
    df_TFG['RCA_binary'] = (df_TFG['RCA'] >= 1).astype(int)
    df_TFG.to_csv('data/output/RCA.csv', index=False)

    years = sorted(df_TFG['year'].unique())
    all_products = sorted(df_TFG['product_hs92_code'].astype(str).unique())
    density_results = []

    for y in years:
        df_year = df_TFG[df_TFG['year'] == y]
        Mcp = df_year.groupby(['country_iso3_code', 'product_hs92_code'])['RCA_binary'].max().unstack(fill_value=0)

        co_occurrence = Mcp.T.dot(Mcp)
        k_p = Mcp.sum(axis=0).values
        max_kp = np.maximum(k_p[:, None], k_p[None, :])
        with np.errstate(divide='ignore', invalid='ignore'):
            phi = np.nan_to_num(co_occurrence.values / max_kp)
        phi_df = pd.DataFrame(phi, index=all_products, columns=all_products)

        Mcp_aligned = Mcp.reindex(columns=all_products, fill_value=0)
        density_t = Mcp_aligned.dot(phi_df).div(phi_df.sum(axis=0), axis=1).fillna(0)
        density_t['year'] = y
        density_t = density_t.set_index('year', append=True)
        density_results.append(density_t)

    density_all_years = pd.concat(density_results)
    density_all_years.to_csv('data/output/density_matrix.csv')
    print(f"Tenemos {density_all_years.shape[0]} filas y {density_all_years.shape[1]} columnas.")


if __name__ == "__main__":
    run()
