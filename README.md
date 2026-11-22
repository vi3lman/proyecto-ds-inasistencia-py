# Inasistencia escolar en la adolescencia paraguaya: magnitud, motivos declarados y brechas territoriales (EPHC 2022–2025)

Trabajo Práctico de **Data Science (Electiva) — Curso TQ**. Proyecto integrador en tres fases:
**Fase 1** (comprensión y análisis exploratorio), **Fase 2** (análisis inferencial) y **Fase 3** (análisis predictivo).

**Integrantes:** Matías Morínigo · César Vielman · Iván Paredes

**Informe final:** [`output/Informe_Final_DataScience_EPHC.pdf`](output/Informe_Final_DataScience_EPHC.pdf)
(fuente editable: [`output/Informe_Final_DataScience_EPHC.docx`](output/Informe_Final_DataScience_EPHC.docx))

---

## Problema

Las estadísticas de matrícula cuentan cuántos estudiantes hay, pero no captan a los adolescentes que no asisten
ni explican por qué. La Encuesta Permanente de Hogares Continua (EPHC) sí lo pregunta al hogar: si la persona
asiste (`ED08`) y, si no, el motivo (`ED10`). Saber dónde se concentra la inasistencia y qué motivos la explican
ayuda a orientar políticas distintas (transferencias, cuidado, ampliación de oferta u orientación). Los
destinatarios son el MEC, el Ministerio de Desarrollo Social y las gobernaciones.

**Pregunta de investigación**

> ¿En qué medida la zona de residencia (urbana/rural) y el departamento se asocian con la tasa de inasistencia
> escolar de los adolescentes de 12 a 17 años en Paraguay, y qué motivos declaran los hogares, entre 2022 y 2025?

## Objetivos

**General.** Analizar la asociación entre zona, departamento e inasistencia escolar (12–17 años, 2022–2025),
caracterizando los motivos declarados.

| OE | Objetivo específico | Fase |
|:--:|---|:--:|
| OE1 | Construir un conjunto 2022–2025 de adolescentes con asistencia, motivo, zona, departamento y factor de expansión. | 1 |
| OE2 | Describir la evolución de la tasa y de los motivos por zona, departamento, edad y sexo. | 1 |
| OE3 | Determinar si las diferencias por zona y departamento, y la asociación zona–motivo, son estadísticamente significativas. | 2 |
| OE4 | Construir un clasificador de inasistencia a partir de variables territoriales y demográficas (zona, departamento, edad y sexo) y socioeconómicas del mismo registro (condición de actividad, pobreza e ingreso per cápita), y compararlo con una línea base. | 3 |
| OE5 | Comunicar hallazgos y limitaciones. | Cierre |

> **Cambio respecto de la Fase 1.** OE4 mencionaba solo zona, departamento, edad y sexo. Por recomendación de la
> docente, para intentar mejorar el modelo de la Fase 3, se agregaron la condición de actividad, la pobreza y el
> ingreso per cápita del hogar. La regresión logística de H5 (Fase 2) ya los señalaba como posibles confusores
> omitidos. El motivo de inasistencia no se usa como predictor porque solo existe cuando el adolescente ya no
> asiste (sería fuga de información).

## Datos y fuente

| Ítem | Valor |
|---|---|
| Fuente | Instituto Nacional de Estadística (INE, ex DGEEC), Paraguay |
| Encuesta | Encuesta Permanente de Hogares Continua (EPHC), rondas anuales 2022–2025 |
| Archivos | Registro de personas `REG02_EPHC_ANUAL_2022.csv` … `REG02_EPHC_ANUAL_2025.csv` |
| Descarga | Portal de microdatos del INE: <https://www.ine.gov.py> (sección *Microdatos* → EPHC) |
| Unidad de análisis | Persona dentro de un hogar, por año de encuesta |
| Universo | 233.595 personas → **24.316 adolescentes de 12 a 17 años** (2,46 millones ponderados; 1.912 no asisten) |
| Licencia | Microdatos de uso público del INE, anonimizados |

- Los CSV crudos **no se versionan** (superan los 25 MB). Hay que descargarlos y copiarlos sin modificar en `data/raw/`.
- El dataset limpio que genera la Fase 1 sí está versionado: `data/processed/dataset_fase1.parquet`.
  Es el **único** archivo que leen las Fases 2 y 3.
- **Formato crítico:** los CSV usan `;` como separador y `,` como decimal. Sin `decimal=','`, el factor de
  expansión se lee como texto. En 2025 el peso se llama `FACTOR`; el notebook lo unifica con `FEX.2022`.
- **Cobertura:** Boquerón y Alto Paraguay no aparecen en ninguna ronda; ningún resultado se extiende a esa región.

## Tecnologías

- **Python 3.11** (requiere ≥ 3.10) y Jupyter.
- pandas, numpy, pyarrow: lectura, limpieza y almacenamiento.
- matplotlib, seaborn: visualizaciones.
- scipy, statsmodels: pruebas de hipótesis, regresión logística y errores estándar agrupados por UPM.
- scikit-learn, joblib: modelado, validación temporal y serialización del modelo.

Entorno con el que se generaron los resultados publicados: Python 3.11.2, pandas 3.0.6, numpy 2.4.6,
scipy 1.17.1, statsmodels 0.15.0, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2, pyarrow 26.0.0,
joblib 1.6.0. Dependencias mínimas en [`requirements.txt`](requirements.txt).

## Estructura del repositorio

```
.
├── data/
│   ├── raw/                  # REG02_EPHC_ANUAL_{2022..2025}.csv (no versionados: ver "Datos y fuente")
│   └── processed/
│       └── dataset_fase1.parquet   # dataset limpio (lo genera la Fase 1; lo leen las Fases 2 y 3)
├── notebooks/
│   ├── Fase1_DataScience_EPHC.ipynb   # comprensión, limpieza, EDA (G1–G8)
│   ├── Fase2_DataScience_EPHC.ipynb   # hipótesis H1–H6, supuestos, contrastes
│   └── Fase3_DataScience_EPHC.ipynb   # modelado, validación temporal, evaluación
├── src/
│   ├── fase2_helpers.py      # funciones estadísticas de la Fase 2
│   └── fase3_helpers.py      # features, partición, pipelines y métricas de la Fase 3
├── scripts/
│   ├── build_fase3.py        # figuras F3_1–F3_6, tablas de errores e importancia, informes HTML de Fase 3
│   └── infer_fase3.py        # inferencia con el modelo serializado sobre datos nuevos
├── output/
│   ├── Informe_Final_DataScience_EPHC.pdf / .docx   # informe final (estructura de la guía, 4 páginas)
│   ├── Fase1.html, Fase2.html, Fase3.html           # notebooks ejecutados exportados
│   ├── Informe_Fase1.pdf/.html, Informe_Fase2.html, Informe_Fase3.html, Informe_Integrador.html
│   ├── figuras/              # G1–G8 (Fase 1), F2_* (Fase 2), F3_* (Fase 3)
│   ├── tablas/               # diccionarios, bitácora, contrastes, post hoc, métricas, CV, errores
│   └── modelos/              # fase3_modelo_final.joblib, fase3_modelos_todos.joblib, fase3_modelo_meta.json
├── requirements.txt
└── README.md
```

## Cómo reproducir el trabajo

```bash
git clone https://github.com/vi3lman/proyecto-ds-inasistencia-py.git
cd proyecto-ds-inasistencia-py

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 0) Copiar los cuatro REG02_EPHC_ANUAL_{2022..2025}.csv en data/raw/

# 1) Fase 1: lee data/raw/ y genera data/processed/dataset_fase1.parquet, G1–G8, diccionarios y bitácora
jupyter nbconvert --to notebook --execute --inplace notebooks/Fase1_DataScience_EPHC.ipynb

# 2) Fase 2: lee data/processed/dataset_fase1.parquet; genera F2_* y las tablas fase2_*
jupyter nbconvert --to notebook --execute --inplace notebooks/Fase2_DataScience_EPHC.ipynb

# 3) Fase 3: lee data/processed/dataset_fase1.parquet; entrena, evalúa y guarda los modelos en output/modelos/
jupyter nbconvert --to notebook --execute --inplace notebooks/Fase3_DataScience_EPHC.ipynb

# Exportar los notebooks ejecutados a HTML
for n in 1 2 3; do
  jupyter nbconvert --to html notebooks/Fase${n}_DataScience_EPHC.ipynb --output-dir output --output Fase${n}.html
done

# Inferencia sobre datos nuevos con el modelo final
python scripts/infer_fase3.py datos.csv --salida predicciones.csv
python scripts/infer_fase3.py --edad 16 --zona Rural --departamento "San Pedro" --sexo Hombre \
    --condicion-actividad Ocupado --pobreza Extrema --ipcm 400000 --todos
```

> `scripts/build_fase3.py` es opcional: regenera las figuras F3_1–F3_6, `fase3_errores_test.csv`,
> `fase3_importancia_rf.csv` y los informes HTML de la Fase 3. **Ojo:** también reescribe
> `notebooks/Fase3_DataScience_EPHC.ipynb` desde una plantilla que no incluye las últimas ediciones manuales
> del notebook. Si lo corrés, recuperá el notebook con `git checkout notebooks/Fase3_DataScience_EPHC.ipynb`
> antes del paso 3.

**Reproducibilidad.** Rutas relativas a la raíz del repositorio y semilla `SEMILLA = 42` en las tres fases.
Los notebooks calculan todas sus tablas y figuras: no dependen de resultados guardados.
El Random Forest puede variar en el tercer decimal según el sistema operativo y la versión de scikit-learn.
Las cifras publicadas (informe, tablas y modelo) salen de una única ejecución con el entorno indicado arriba.

## Metodología (resumen)

- **Fase 1.** Concatenación de las cuatro rondas, selección de 16 variables, filtro 12–17 años y bitácora de
  limpieza. No hay duplicados (clave `UPM+NVIVI+NHOGA+L02+año`). Los faltantes de motivo y sector son
  estructurales y no se imputan. Todos los descriptivos se ponderan por el factor de expansión. Ocho
  visualizaciones (G1–G8).
- **Fase 2.** α = 0,05 declarado a priori; seis hipótesis. Pruebas: z de dos proporciones, χ² de independencia y
  de homogeneidad, ρ de Spearman y regresión logística múltiple. Se verifican los supuestos propios de cada
  prueba. Por el muestreo por conglomerados (efecto de diseño ≈ 2,34), todas las decisiones usan errores
  estándar agrupados por UPM o bootstrap por UPM (2000 réplicas). Corrección por Benjamini–Hochberg y Bonferroni.
- **Fase 3.** Clasificación binaria de `no_asiste` (≈ 7,9 % positivos). Partición cronológica: entrenamiento
  2022–2024 y prueba solo 2025. Validación cruzada temporal expansiva para los hiperparámetros y umbral calibrado
  con F2 en 2024. Se comparan la línea base mayoritaria, una regresión logística, un Random Forest y un
  HistGradientBoosting.

## Síntesis de resultados

**Hallazgos exploratorios (Fase 1)**

- La tasa nacional ponderada de inasistencia baja de **8,5 % (2022) a 6,3 % (2025)**.
- La tasa **rural (11,4 %) más que duplica a la urbana (4,9 %)** en los cuatro años. La brecha se achica de 7,6 a
  6,0 puntos porque mejora el campo.
- Crece con la edad: **1,1 % a los 12 años y 18,5 % a los 17**. El problema está en la transición a la Educación Media.
- Entre departamentos va de **2,1 % en Capital** a cerca de **12 % en Itapúa, San Pedro y Canindeyú**.
- Tres motivos explican el 69 % de los casos: falta de recursos (25,3 %), no quiere estudiar (23,2 %) y motivos
  familiares (20,4 %). La falta de una institución cercana es casi exclusivamente rural (10,6 % frente a 0,6 %).

**Contrastes de hipótesis (Fase 2)** — las seis H₀ se rechazan con p ajustados por UPM
([`output/tablas/fase2_resumen_contrastes.csv`](output/tablas/fase2_resumen_contrastes.csv)):

| H | Hipótesis alternativa | Prueba | Efecto [IC 95 %] |
|---|---|---|---|
| H1 | p_rural > p_urbana | z de 2 proporciones | Δp = 6,4 pp [5,1; 7,6]; RR = 2,30; h = 0,24 |
| H2 | Zona y motivo asociados | χ² 2×5 | V = 0,25 [0,21; 0,29] |
| H3 | Las tasas difieren entre los 16 departamentos | χ² 16×2 | V = 0,12 [0,10; 0,14]; los 15 superan a Capital |
| H4 | ρ(edad, no asiste) > 0 | Spearman | ρ = 0,22 [0,20; 0,23] |
| H5 | OR rural ≠ 1, ajustado por departamento, edad y sexo | Regresión logística | OR = 2,30 [1,93; 2,74] |
| H6 | La mezcla de motivos de 2025 difiere de 2022–2024 | χ² 2×5 | V = 0,10 [0,07; 0,15] |

**Modelo predictivo (Fase 3)** — prueba 2025, n = 5.753, 407 positivos
([`output/tablas/fase3_metricas.csv`](output/tablas/fase3_metricas.csv)):

| Modelo | Umbral | Exactitud | Precisión | Recall | F1 | AUC-ROC |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| Línea base (clase mayoritaria) | — | 0,929 | 0,000 | 0,000 | 0,000 | — |
| Regresión logística | 0,525 | 0,783 | 0,199 | 0,683 | 0,309 | 0,823 |
| **Random Forest** (elegido por CV, F1 = 0,363) | 0,40 | 0,806 | 0,216 | 0,663 | **0,326** | 0,819 |
| HistGradientBoosting | 0,55 | 0,814 | 0,225 | 0,666 | 0,336 | 0,828 |

- El Random Forest detecta **270 de 407** adolescentes que no asisten. Uno de cada cinco señalados efectivamente
  no asiste, el triple de la prevalencia.
- Las variables más importantes son el ingreso per cápita, la edad y la condición de actividad.
- Hay sobreajuste (F1 0,46 en entrenamiento frente a 0,33 en prueba). Los falsos positivos se concentran en la zona rural.
- El modelo sirve para **priorizar la focalización**, no para decisiones individuales ni para atribuir causas.

**Conclusión.** La inasistencia bajó entre 2022 y 2025, pero la brecha rural–urbana persiste aun controlando
departamento, edad y sexo (OR ≈ 2,3). El problema se concentra en la Educación Media, y la falta de oferta es un
motivo rural. Las prioridades que sugieren los datos son ampliar la oferta educativa rural y retener a los
adolescentes en la transición a la Educación Media.

**Limitaciones.** Son asociaciones transversales, no causales. Hay corte transversal repetido (no panel), sin
cobertura del Chaco. La inferencia ajusta por UPM pero no usa estratos ni réplicas oficiales. Hay un solo año de
prueba y posible causalidad inversa entre trabajo y asistencia.

## Figuras y tablas principales

| Archivo | Contenido |
|---|---|
| `output/figuras/G1_serie_tasa_zona.png` … `G8_dispersion_n_tasa.png` | Visualizaciones exploratorias de la Fase 1 |
| `output/figuras/F2_1_tasa_zona.png` … `F2_6_motivo_periodo.png` | Una figura por hipótesis de la Fase 2 (más Q-Q del bootstrap) |
| `output/figuras/F3_notebook_eval.png`, `F3_notebook_imp.png` | Matriz de confusión, ROC e importancia del modelo elegido |
| `output/figuras/F3_1_metricas_test.png` … `F3_6_errores.png` | Comparación de modelos, train vs. test y análisis de errores |
| `output/tablas/diccionario_datos_original.csv`, `diccionario_datos_final.csv` | Diccionarios de datos |
| `output/tablas/bitacora_limpieza.csv` | Bitácora de limpieza (filas antes/después) |
| `output/tablas/fase2_resumen_contrastes.csv`, `fase2_posthoc_h3.csv`, `fase2_residuos_h6.csv` | Resultados de la Fase 2 |
| `output/tablas/fase3_metricas.csv`, `fase3_cv_*.csv`, `fase3_errores_test.csv`, `fase3_importancia_rf.csv` | Resultados de la Fase 3 |
