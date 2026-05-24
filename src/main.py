import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import carga_ficheros
import calculos
import PCA_Clustering
import analisis_resultados
import analisis_arquetipos


def main():
    print("=" * 60)
    print("  PASO 1/4: Carga y limpieza de datos")
    print("=" * 60)
    carga_ficheros.run()

    print("\n" + "=" * 60)
    print("  PASO 2/4: Cálculo de RCA, proximidad y densidad")
    print("=" * 60)
    calculos.run()

    print("\n" + "=" * 60)
    print("  PASO 3/4: PCA y clustering")
    print("=" * 60)
    PCA_Clustering.run()

    print("\n" + "=" * 60)
    print("  PASO 4/4: Análisis de resultados")
    print("  (trayectorias, transiciones y falsos negativos)")
    print("=" * 60)
    analisis_resultados.run()

    print("\n" + "=" * 60)
    print("  PASO 5/5: Análisis de membresía por arquetipo")
    print("=" * 60)
    analisis_arquetipos.run()

    print("\n" + "=" * 60)
    print("  Pipeline completado.")
    print("  Outputs en data/output/")
    print("=" * 60)


if __name__ == "__main__":
    main()
