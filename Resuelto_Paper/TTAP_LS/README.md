# TTAP · reconstrucción de los resultados y búsqueda local

Este directorio es autónomo. **No hay que volver a resolver A ni B**. Contiene las observaciones originales, los 600 resultados de búsqueda local, los controles de Talcahuano y cinco corridas del piloto de 60 s. El notebook no llama a HiGHS, no descarga datos y no importa los scripts de optimización. Sirve para revisar las cifras y regenerar las figuras y tablas.

## Inicio rápido

1. Descomprime o clona la carpeta completa, incluidos data/ y replica/. No descargues solo el notebook.
2. En un entorno Python 3.12 instala las dependencias con `python -m pip install -r requirements.txt`.
3. Abre [TTAP_LS.ipynb](TTAP_LS.ipynb) y ejecuta sus celdas de arriba abajo. En la sección 1 cambia dpi, formatos, tamaños, colores, bandas y límites verticales de A y B. También puedes usar `python rebuild.py` desde esta carpeta sin Jupyter.
4. Las salidas se escriben en build/. Las figuras vectoriales son PDF; PNG usa 600 dpi. Puedes pedir SVG. Para actualizar la versión ZIP del artículo sustituye los PDF homónimos en la raíz y copia el contenido de build/tex/ en rows/. Las figuras del original sobre la red y la geografía no dependen de los resultados y se mantienen en el proyecto de LaTeX.

## Qué hay detrás de los números

- **A y B.** Se reutilizan 2.250 + 2.700 llamadas históricas, incluidas las tres inicializaciones para cada límite. La comparación empareja por experimento, tamaño, semilla y regla. Se verifican huellas del modelo y del escenario, los cuatro blobs de origen y la igualdad de los 600 valores de partida dentro de 1e-9. La búsqueda local no se entregó a HiGHS en esos archivos.
- **Elegir la semilla.** G es el mayor puntaje de GB y GD en una instancia. J es el mayor de GB+LS y GD+LS. oneLS mejora solo la regla que gana antes de la revisión (GB si hay empate a 1e-6). No es el máximo de dos promedios. Tanto el vecino como la colocación de los retornos se evalúan con el objetivo original.
- **Calidad.** En quality.csv, Z y las columnas de brecha `*_gap` usan 150 certificados en A y 116 en B. Son porcentajes calculados con la razón de medias. Los recuentos de cambios de ganador, extra, meanJ_all, meanG_all y los intervalos usan las 150 instancias de cada experimento. lower = media de max(J,Cold final); upper = media de las cotas duales recortadas en 1 (1 si no hay cota). No confundir el intervalo de B completa con una brecha puntual de 4,34 % ni con un intervalo estadístico.
- **Relojes.** certification.csv resume corridas independientes. checkpoint_pairs.csv utiliza solo los eventos recibidos hasta cada corte de la corrida más larga, incluida la opción de conservar el plan inicial. checkpoints.csv separa observación, respaldo y certificado; loss_pct es la media de brechas individuales en el subconjunto con referencia. Los recuentos wins/ties/losses para las configuraciones cálidas descuentan la alternativa de retener exactamente el mismo plan mientras se corre Cold. La curva horizontal LS es una referencia de calidad, no una corrida a tiempo cero. Los resultados finales tardíos nunca se retrotraen a un corte.
- **Talcahuano.** Las primeras cinco filas de case_summary.csv son las dos reglas, sus dos revisiones y el óptimo sin mínimo de servicio. N29, N30 y N30-122 son escenarios con una obligación de servicio, no algoritmos adicionales. case_tasks.csv permite explicar las pérdidas en cada solicitud. alternative.csv contrasta otra solución óptima publicada: cambia la hora de ocho servicios; no se combinan rutas de versiones diferentes.
- **Piloto de Talcahuano.** Se aplicaron cinco condiciones nuevas al modelo nominal: Cold, GB, GD, GB+LS y GD+LS. Los JSON y logs en data/pilot60/ distinguen entrega, aceptación y tiempo de recepción. Se evaluó una vez cada tratamiento, en orden GB, GD, GBLS, GDLS y Cold. La preparación precede al reloj. Se descartó un intento preliminar de Cold que no terminó por una incompatibilidad al leer el callback. Los cinco registros válidos usan el mismo código corregido. No usar estos tiempos para comparar hardware con A y B. Las rutas finales del piloto están en data/pilot_routes/.
- **Umbral.** El supervisor externo descarta reportes tardíos, interrumpe al proceso de solución antes del límite y detiene el lote si la limpieza sobrepasa el presupuesto. Los 60 s no son un plazo total desde la recepción de la demanda. Un sistema operativo de propósito general no ofrece plazos de tiempo real. Las corridas originales no se modificaron para ocultar excesos.

## Archivos y trazabilidad

Las cuatro fuentes de data/archive/ son copias de metrics.csv y trace.csv de [ttap_publication_data](https://github.com/educarrascov/DISC_TESIS/tree/78b45e40ccacc9c2490edd39d44d4f768d507ce9/Resuelto_Paper/ttap_publication_data) (A_paper_full_997dc6f9b016 y B_paper_full_a1dfd983cde0). Los archivos talcahuano_base.csv y talcahuano_origen.csv proceden de figures_ttap_GPS de la misma revisión. La red nominal de Talcahuano usa el caso original de 33c6a420; el código de generación sintética procede de 07dd9004. Las rutas de los dos arranques LS en cada instancia están en data/ls.jsonl; un valor null significa vuelta a base y recuperación. Las filas de los ocho controles del caso se mantienen en data/prueba y data/matched122. SHA256SUMS.txt cubre los insumos y el código. Los resultados derivados para consulta rápida están en results/; build/ se puede borrar y reconstruir.

## Verificación y ejecuciones opcionales

Estos pasos están deliberadamente separados de la reproducción de gráficos. Para las comprobaciones numéricas usa Python 3.12 y SciPy 1.17.0 además de los paquetes anteriores.

    python replica/verify_routes.py
    python replica/verify_gps.py

El primer comando vuelve a recorrer las 600 soluciones sin optimizar. El segundo reconstruye las restricciones del caso, comprueba los ocho planes, las cuatro semillas entregadas y las cinco soluciones devueltas. Regenera build/pilot_routes/. Si la versión de Python cambia el orden de estados y la huella, el programa se detiene antes de interpretar índices incompatibles.

Para **repetir voluntariamente** una búsqueda local (no ejecuta HiGHS):

    python replica/local_ab.py --exp A --sizes 20 --seeds 1 --limit 15 --out build/ls_nueva

Para **repetir voluntariamente** el piloto (sí ejecuta HiGHS, no toca A ni B):

    python replica/talcahuano_pilot.py --seconds 60 --methods GB GD GBLS GDLS Cold --dest build/piloto_nuevo

El piloto usa la interfaz interna de SciPy 1.17.0 que incorpora HiGHS 1.8.0; esa parte no es una API estable. Un proceso nuevo por condición, un hilo, semilla 0. No hay ciclos de reinicio. Por defecto el límite interno es 59,5 s, el externo detiene a 59,9 s. El reloj empieza después de preparar el modelo y enviar la solución. El tiempo, la trayectoria y el estado alcanzado pueden cambiar con la máquina. El notebook lee exclusivamente la evidencia congelada y nunca sustituye los archivos fuente con repeticiones locales.
