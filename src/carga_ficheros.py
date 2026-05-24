import pandas as pd
import numpy as np
import wbdata
import datetime


def run():
    df_v1 = pd.read_csv('data/input/hs92_country_product_year_4.csv')
    print(f"Tenemos {df_v1.shape[0]} filas y {df_v1.shape[1]} columnas.")
    print("\nLas variables del dataset son:")
    print(list(df_v1.columns))
    df_v1.info()

    df_v2 = df_v1[['country_iso3_code', 'product_hs92_code', 'year', 'export_value']].copy()
    # Estandarizar códigos de producto a 4 dígitos con cero inicial (ej: 101 → "0101")
    # El input almacena los códigos como enteros, perdiendo el cero inicial de los productos
    # cuyo código HS92 empieza por 0. Esta normalización garantiza unicidad de códigos.
    df_v2['product_hs92_code'] = df_v2['product_hs92_code'].astype(str).str.zfill(4)
    # Reagrupar por si algún código queda duplicado tras la estandarización
    df_v2 = df_v2.groupby(['country_iso3_code', 'product_hs92_code', 'year'], as_index=False)['export_value'].sum()
    print(f"Ahora tenemos {df_v2.shape[0]} filas y {df_v2.shape[1]} columnas.")

    number_of_countries = df_v2['country_iso3_code'].nunique()
    number_of_years = df_v2['year'].nunique()
    number_of_products = df_v2['product_hs92_code'].nunique()
    total_possible = number_of_countries * number_of_years * number_of_products
    total_present = len(df_v2)
    total_missing = total_possible - total_present
    print(f"Posibles combinaciones (Universo): {total_possible:,.0f}")
    print(f"Registros reales (Presentes):      {total_present:,.0f}")
    print(f"Registros faltantes (Huecos):      {total_missing:,.0f}")

    countries = df_v2['country_iso3_code'].unique()
    products = df_v2['product_hs92_code'].unique()
    years = range(df_v2['year'].min(), df_v2['year'].max() + 1)
    possible_combinations = pd.MultiIndex.from_product(
        [countries, products, years],
        names=['country_iso3_code', 'product_hs92_code', 'year']
    )
    print(f"Dimensiones de la matriz completa: {len(possible_combinations)} filas.")

    df_v3 = df_v2.drop_duplicates(subset=['country_iso3_code', 'product_hs92_code', 'year']) \
                      .set_index(['country_iso3_code', 'product_hs92_code', 'year'])
    df_v4 = df_v3.reindex(possible_combinations).reset_index()
    print(f"Original rows: {len(df_v3):,.0f}")
    print(f"Final rows:    {len(df_v4):,.0f}")

    gap_analysis = df_v4.groupby(['country_iso3_code', 'product_hs92_code'])['export_value'].count()
    n_years = df_v4['year'].nunique()
    never_traded = gap_analysis[gap_analysis == 0]
    partially_traded = gap_analysis[(gap_analysis > 0) & (gap_analysis < n_years)]
    fully_traded = gap_analysis[gap_analysis == n_years]
    print(f"1. Never Traded (To fill with 0):      {len(never_traded):,.0f}")
    print(f"2. Partially Traded (To Interpolate):  {len(partially_traded):,.0f}")
    print(f"3. Fully Complete (No changes):        {len(fully_traded):,.0f}")

    df_v6 = df_v4.copy()
    df_v6['export_value'] = df_v6.groupby(['country_iso3_code', 'product_hs92_code'])['export_value'] \
                                 .transform(lambda group: group.interpolate(method='linear', limit=5, limit_direction='both'))

    print(f"NaNs in df_v4 (Start): {df_v4['export_value'].isna().sum():,.0f}")
    print(f"NaNs in df_v6 (End):   {df_v6['export_value'].isna().sum()}")

    min_year = df_v6['year'].min()
    max_year = df_v6['year'].max()
    all_years_set = set(range(min_year, max_year + 1))
    print(f"El intervalo de años es ({min_year}, {max_year})")

    def find_missing(grupo):
        return sorted(all_years_set - set(grupo['year'].unique()))

    scan = df_v2.groupby('country_iso3_code')[['year']].apply(find_missing)
    country_missing = scan[scan.apply(len) > 0]
    print(f"Países con años faltantes: {len(country_missing)}")

    more_than_10 = country_missing[country_missing.apply(len) >= 10]
    less_than_10 = country_missing[country_missing.apply(len) < 10]
    print(f"Países con 10 o más años perdidos: {len(more_than_10)}")
    print(f"Países con menos de 10 años perdidos: {len(less_than_10)}")

    df_v7 = df_v6[~df_v6['country_iso3_code'].isin(more_than_10.index)].copy()

    start_date = datetime.datetime(min_year, 1, 1)
    end_date = datetime.datetime(max_year, 1, 1)

    all_countries_wb = wbdata.get_countries()
    valid_ids = {c['id'] for c in all_countries_wb}
    valid_countries = [p for p in less_than_10.index if p in valid_ids]
    invalid_codes = [p for p in less_than_10.index if p not in valid_ids]
    print(valid_countries)
    print(len(valid_countries))
    print(invalid_codes)
    print(len(invalid_codes))
    name_to_iso = {c['name']: c['id'] for c in all_countries_wb}

    df_wb = wbdata.get_dataframe(
        {'TX.VAL.MRCH.CD.WT': 'total_exports_wb'},
        country=valid_countries,
        date=(start_date, end_date)
    )
    df_wb = df_wb.reset_index()
    df_wb['year'] = df_wb['date'].astype(int)
    df_wb['country_iso3_code'] = df_wb['country'].map(name_to_iso)
    df_wb = df_wb.set_index(['country_iso3_code', 'year'])['total_exports_wb']

    new_rows = []
    for country, missing_years in less_than_10.items():
        country_data = df_v7[df_v7['country_iso3_code'] == country]
        present_years = country_data['year'].unique()
        if len(present_years) == 0:
            continue

        for target_year in missing_years:
            ref_year = min(present_years, key=lambda x: abs(x - target_year))
            ref_data = country_data[country_data['year'] == ref_year]
            total_original_ref = ref_data['export_value'].sum()
            ratio = 1.0

            wb_target = df_wb.get((country, target_year))
            if wb_target is not None and not pd.isna(wb_target) and total_original_ref > 0:
                ratio = wb_target / total_original_ref

            simulated_data = ref_data.copy()
            simulated_data['year'] = target_year
            simulated_data['export_value'] *= ratio
            new_rows.append(simulated_data)

    print(f"Proceso terminado. Se han generado {len(new_rows)} bloques de datos.")

    if new_rows:
        df_nuevas = pd.concat(new_rows, ignore_index=True)
        claves_reparadas = pd.MultiIndex.from_arrays(
            [df_nuevas['country_iso3_code'], df_nuevas['year']]
        ).unique()
        idx_v7 = pd.MultiIndex.from_arrays([df_v7['country_iso3_code'], df_v7['year']])
        df_final = pd.concat([df_v7[~idx_v7.isin(claves_reparadas)], df_nuevas], ignore_index=True)
        df_final = df_final.sort_values(['country_iso3_code', 'year', 'product_hs92_code'])
        print(f"¡Éxito! Se han rellenado filas nuevas y eliminado los huecos vacíos.")
        print(f"Filas nuevas añadidas: {len(df_nuevas)}")
        print(f"Dimensiones finales: {df_final.shape}")
    else:
        print("No se encontraron datos nuevos para rellenar.")
        df_final = df_v6

    df_final = df_final.fillna(0)
    df_final.to_csv('data/output/dataset_final.csv', index=False)


if __name__ == "__main__":
    run()
