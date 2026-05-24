# Arquetipos de complejidad económica: una aproximación mediante *clustering*, ventaja comparativa revelada y matrices de transición

**Trabajo de Fin de Grado** · Grado en Economía · Universidad de La Laguna  
**Autora:** Alba Delgado Carrasco · **Tutor:** Ángel Simón Marrero Linares · Mayo 2026

---

## Descripción

Este proyecto identifica y caracteriza arquetipos de complejidad económica a escala mundial a partir del perfil completo de densidades de cada país en el Espacio de Productos. A diferencia de los índices escalares tradicionales (ECI, OCI), se construyen vectores de densidad sobre 1.243 productos HS92 para el periodo 1995–2023, que se reducen dimensionalmente mediante PCA y se agrupan con K-Means. Las matrices de transición permiten analizar la inercia estructural y la movilidad entre arquetipos a lo largo del tiempo.

Los resultados revelan cuatro arquetipos productivos: **Núcleo Industrial Avanzado**, **Industrialización Alta**, **Industrialización Media** y **Transición/Recursos**.

## Estructura del repositorio

```
src/                        # Pipeline principal
│   main.py                 # Punto de entrada — ejecuta los 5 pasos en orden
│   carga_ficheros.py       # Carga y limpieza de datos
│   calculos.py             # RCA, proximidad y densidad
│   PCA_Clustering.py       # Reducción dimensional y clustering
│   analisis_resultados.py  # Generación de figuras y matrices de transición
│   analisis_arquetipos.py  # Análisis de membresía por arquetipo
data/input/
│   product_hs92.csv        # Diccionario de productos HS92
│   hs92_data_dictionary.csv
pyproject.toml              # Dependencias del proyecto
uv.lock
```

## Datos

Antes de ejecutar el pipeline es necesario descargar los siguientes archivos y colocarlos en `data/input/`:

| Archivo | Descripción | Enlace |
|---|---|---|
| `hs92_country_product_year_4.csv` | Flujos de exportación por país, producto y año (1995–2023) | [Harvard Dataverse](https://dataverse.harvard.edu/file.xhtml?fileId=13685110&version=18.0) |
| `product_hs92.csv` | Clasificación de productos HS92 | [Harvard Dataverse](https://dataverse.harvard.edu/file.xhtml?fileId=13438093&version=12.0) |

## Clonar el repositorio

```bash
git clone https://github.com/albadelcarrasco/economic-complexity-arechtypes.git
cd economic-complexity-archetypes
```

## Instalación

Con [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

Con pip:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn networkx wbdata ipykernel
```

## Ejecución

Con [uv](https://github.com/astral-sh/uv):

```bash
uv run src/main.py
```

Con pip:
```bash
python src/main.py
```

El pipeline ejecuta los 5 pasos secuencialmente y guarda todos los outputs (figuras en PNG y EPS, CSVs intermedios) en `data/output/`.
