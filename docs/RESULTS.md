# Resultados

> Parte de [ThoraxLens-AI](../README.md). Metodología en [METHODOLOGY.md](METHODOLOGY.md).

## Rendimiento del modelo final (ensemble d320 + cnx)
Evaluado **una sola vez** sobre el test oficial de NIH (25.596 imágenes, pacientes disjuntos de train/val): **macro-AUC 0.827** (IC95 por paciente [0.821, 0.833]). Calibración (Platt por clase, ajustada en validación): Brier skill score macro 0.139 frente a predecir la prevalencia, y la media del score por clase difiere de la prevalencia real en 0.007 (media absoluta).

| Patología | AUC test | Prevalencia test | Umbral espec. ≥ 90 % | Umbral F1 máx. | Umbral Youden |
|---|---|---|---|---|---|
| Atelectasis | 0.787 | 12.8 % | 0.237 | 0.200 | 0.118 |
| Cardiomegaly | 0.902 | 4.2 % | 0.039 | 0.167 | 0.020 |
| Effusion | 0.836 | 18.2 % | 0.238 | 0.251 | 0.104 |
| Infiltration | 0.712 | 23.9 % | 0.283 | 0.206 | 0.149 |
| Mass | 0.845 | 6.8 % | 0.074 | 0.243 | 0.038 |
| Nodule | 0.782 | 6.3 % | 0.105 | 0.131 | 0.058 |
| Pneumonia | 0.744 | 2.2 % | 0.027 | 0.037 | 0.010 |
| Pneumothorax | 0.879 | 10.4 % | 0.058 | 0.164 | 0.025 |
| Consolidation | 0.762 | 7.1 % | 0.099 | 0.118 | 0.045 |
| Edema | 0.857 | 3.6 % | 0.034 | 0.123 | 0.017 |
| Emphysema | 0.937 | 4.3 % | 0.019 | 0.177 | 0.012 |
| Fibrosis | 0.841 | 1.7 % | 0.034 | 0.105 | 0.010 |
| Pleural Thickening | 0.794 | 4.5 % | 0.060 | 0.107 | 0.023 |
| Hernia | 0.906 | 0.3 % | 0.003 | 0.431 | 0.003 |

**Puntos de operación** (umbrales ajustados en validación; métricas macro en test; *alertas/sana* = patologías marcadas de media en una radiografía *No Finding*):

| Punto de operación | Sensibilidad | Especificidad | F1 | Alertas/sana |
|---|---|---|---|---|
| **Alta especificidad (≥ 90 % en val) — por defecto** | 0.656 | 0.829 | 0.305 | 1.95 |
| F1 máximo | 0.463 | 0.893 | 0.357 | 1.28 |
| Alta sensibilidad (Youden) | 0.843 | 0.632 | 0.247 | 4.19 |

La especificidad cae de 90 % en validación a ~83 % en test: el test oficial de NIH tiene pacientes con más seguimientos y patología (cambio de distribución conocido). En los 15 primeros casos de muestra, pasar de Youden a especificidad ≥ 90 % reduce las alertas en las 3 radiografías sanas de 16 a 7 y mantiene la patología correcta marcada en 7 de 12 casos (10 de 12 con Youden).

Curvas ROC: [`reports/roc_curves.png`](../reports/roc_curves.png) · métricas completas: [`reports/metrics.json`](../reports/metrics.json) · logits de todos los candidatos: [`reports/candidates/`](../reports/candidates). Referencia habitual: CheXNet ≈ 0.84 de AUC medio, con otro protocolo de split (no directamente comparable). Hernia tiene muy pocos casos de test, así que su AUC es ruidosa. El F1 es bajo porque las clases son raras; el AUC (independiente del umbral) es la métrica principal.

## Localización (validada contra cajas anotadas de NIH)
NIH publica `BBox_List_2017.csv`: **984 cajas dibujadas a mano sobre 880 radiografías** (8 patologías), todas ellas dentro del test oficial, por lo que el modelo nunca las vio. Se explica cada par (imagen, patología) anotado *independientemente de lo que prediga el modelo* (mide dónde mira para una etiqueta dada, no la clasificación) con los parámetros de `config.explain` sin tocar (umbral 0.65, fijado antes de ver ningún resultado). Reproducible con `python -m thoraxlens.localization` (resultados en [`reports/localization.json`](../reports/localization.json)).

Cada métrica se compara con un **control nulo**: las mismas cajas predichas frente a las cajas anotadas de *otra* imagen con la misma patología (lo que se obtendría sin mirar la imagen). Entre paréntesis, el nulo.

| Patología | n | Pointing game (nulo) | IoU medio (nulo) | IoU ≥ 0.1 (nulo) | IoU ≥ 0.3 (nulo) | IoU ≥ 0.5 |
|---|---|---|---|---|---|---|
| Atelectasis | 180 | 0.41 (0.11) | 0.23 (0.07) | 0.73 (0.16) | 0.31 (0.00) | 0.09 |
| Cardiomegaly | 146 | 0.97 (0.85) | 0.35 (0.28) | 1.00 (0.97) | 0.66 (0.40) | 0.06 |
| Effusion | 153 | 0.51 (0.18) | 0.26 (0.09) | 0.76 (0.42) | 0.38 (0.00) | 0.10 |
| Infiltration | 123 | 0.67 (0.29) | 0.35 (0.14) | 0.87 (0.62) | 0.55 (0.02) | 0.26 |
| Mass | 85 | 0.44 (0.13) | 0.25 (0.07) | 0.76 (0.18) | 0.35 (0.00) | 0.12 |
| Nodule | 79 | 0.18 (0.02) | 0.09 (0.02) | 0.32 (0.00) | 0.01 (0.00) | 0.01 |
| Pneumonia | 120 | 0.74 (0.30) | 0.38 (0.13) | 0.87 (0.66) | 0.65 (0.01) | 0.33 |
| Pneumothorax | 98 | 0.14 (0.08) | 0.09 (0.04) | 0.28 (0.07) | 0.12 (0.00) | 0.00 |
| **Global** | **984** | **0.54 (0.27)** | **0.26 (0.11)** | **0.73 (0.42)** | **0.41 (0.06)** | **0.13** |

- **Global:** el máximo del mapa cae dentro de una caja anotada en el **54 %** de los casos (IC95 por paciente [51, 57] %) frente al 27 % del nulo; IoU medio **0.26** [0.25, 0.27] frente a 0.11. La energía del mapa dentro de las cajas es 24 % cuando estas ocupan el 7.7 % de la imagen.
- **Funciona** para Pneumonia, Infiltration, Effusion, Mass y Atelectasis (muy por encima del nulo en IoU ≥ 0.3). **No funciona** para **Pneumothorax** (pointing 0.14, casi el nulo 0.08) y **Nodule** (0.18): son lesiones pequeñas o periféricas que un mapa de 10×10 celdas no resuelve. No uses las cajas de esas dos clases como localización.
- **Cardiomegaly** parece casi perfecta (0.97) pero engaña: el corazón siempre está en el mismo sitio y el nulo ya acierta el 85 %. El IoU ≥ 0.3 (0.66 frente a 0.40 del nulo) es la lectura honesta.
- IoU ≥ 0.5 solo se alcanza en el 13 % de los pares: las cajas son **orientativas**, no delimitan la lesión.
- Sensibilidad (descriptiva, **no** se usó para reelegir el umbral): IoU medio con umbral de mapa 0.3 / 0.4 / 0.5 / **0.65** / 0.8 = 0.26 / 0.28 / 0.29 / **0.26** / 0.15.

