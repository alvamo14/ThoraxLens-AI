# Metodología

> Parte de [ThoraxLens-AI](../README.md).

## Rigor clínico: cero data leakage

NIH contiene varias radiografías por paciente. Se respetan las listas oficiales `train_val_list.txt` / `test_list.txt` y `train_val` se subdivide **por Patient ID** (`data.val_fraction`). Con las listas oficiales (~77 % / ~23 %) y `val_fraction: 0.12` resulta ≈ **68 / 9 / 23 %** de las imágenes (un 80/10/10 estricto es incompatible con el test oficial de NIH; sin listas se usa un 80/10/10 agrupado). El script de Kaggle y `tests/test_leakage.py` verifican que la intersección de Patient ID entre splits es exactamente `set()`.

## Selección de modelo (protocolo)
Se entrenaron **tres candidatos** con el mismo pipeline, el mismo split y los mismos hiperparámetros (AdamW, lr 3·10⁻⁴, EMA, ImageNet; **sin ajuste de hiperparámetros por modelo**), cambiando solo arquitectura, resolución y épocas: DenseNet-121 a 224 px (d224, 10 épocas), DenseNet-121 a 320 px (d320, 8) y ConvNeXt-Tiny a 256 px (cnx, 8). Con ellos se formaron los **7 candidatos** posibles (modelos solos y promedios de logits estandarizados con estadísticos de validación).

**Regla fijada antes de mirar el test:** se elige el candidato con mayor macro-AUC en *validación*. El test no interviene en la elección (se publica el de todos los candidatos por transparencia; `reports/model_selection.json`). Los intervalos son percentiles bootstrap **por paciente** (1000 remuestreos: se remuestrean pacientes completos con todas sus radiografías, porque las imágenes de un mismo paciente están correlacionadas).

| Candidato | Macro-AUC val (IC95) | Macro-AUC test (IC95) |
|---|---|---|
| **d320 + cnx** ← elegido | 0.8564 [0.847, 0.864] | 0.8274 [0.821, 0.833] |
| d224 + d320 + cnx | 0.8547 [0.844, 0.863] | 0.8274 [0.821, 0.833] |
| DenseNet-121 320 px (d320) | 0.8520 [0.843, 0.859] | 0.8216 [0.815, 0.827] |
| d224 + cnx | 0.8517 [0.841, 0.860] | 0.8250 [0.819, 0.830] |
| d224 + d320 | 0.8507 [0.840, 0.859] | 0.8234 [0.817, 0.829] |
| ConvNeXt-Tiny 256 px (cnx) | 0.8494 [0.839, 0.857] | 0.8198 [0.813, 0.825] |
| DenseNet-121 224 px (d224) | 0.8419 [0.830, 0.851] | 0.8166 [0.810, 0.822] |

Diferencias **pareadas** (mismos pacientes remuestreados) entre el elegido y el resto:

| Elegido − otro | Δ AUC val (IC95) | Δ AUC test (IC95) |
|---|---|---|
| d224 | +0.0147 [+0.0105, +0.0201] | +0.0108 [+0.0089, +0.0128] |
| d320 | +0.0044 [+0.0026, +0.0061] | +0.0057 [+0.0038, +0.0078] |
| cnx | +0.0071 [+0.0053, +0.0089] | +0.0076 [+0.0062, +0.0090] |
| d224 + d320 | +0.0058 [+0.0035, +0.0084] | +0.0040 [+0.0025, +0.0055] |
| d224 + cnx | +0.0048 [+0.0028, +0.0075] | +0.0024 [+0.0013, +0.0034] |
| d224 + d320 + cnx | +0.0017 [+0.0004, +0.0033] | -0.0001 [-0.0007, +0.0006] |

La ganancia del ensemble elegido sobre cada modelo individual y sobre los otros ensembles de dos modelos es positiva y su intervalo excluye el 0 tanto en validación como en test. El ensemble de tres modelos no añade nada en test (Δ = −0.0001, IC que incluye 0), así que se mantiene el de dos, más simple. *Matices:* el remuestreo por paciente apenas ensancha los intervalos respecto al remuestreo por imagen (el orden de las filas de los logits se reconstruye desde los metadatos de NIH y se verifica etiqueta a etiqueta contra el split guardado: `compare --meta-dir`); comparar 7 candidatos en validación sesga ligeramente al alza el AUC de validación del elegido, pero no el del test.

## Mejoras incluidas respecto a un baseline estándar
- **Caché de imágenes + augmentation en GPU, sin DataLoader**: el cuello de botella real es decodificar 112k PNG de 1024² en cada época; se decodifican una sola vez y el split de train vive en la GPU libre (sin procesos worker, con huella de RAM mínima).
- **EMA de pesos**, warm-up + coseno, `pos_weight` recortado (Hernia ≈ 0,2 % de prevalencia), gradient clipping, `channels_last`.
- **Platt scaling por clase** (el `pos_weight` inflaba los scores; la temperatura global sale T≈1.0 y no lo corrige) y **tres puntos de operación por clase**, todo ajustado solo en validación.
- **Grad-CAM++ de grafo truncado**: como solo hace falta el gradiente respecto a las activaciones de la capa objetivo, se corta el grafo de autograd ahí (mapas idénticos bit a bit, verificado en `tests/`): el pico de memoria del ensemble pasa de ~1015 MB a ~600 MB y cada análisis completo tarda ~0,9 s en CPU.
- `HorizontalFlip` desactivado por defecto (anatómicamente incorrecto: el corazón cambiaría de lado).
- Ideas pendientes: más semillas por arquitectura, resolución 384 px, una capa de mayor resolución espacial (p. ej. `denseblock3` con otro post-procesado) para lesiones pequeñas como nódulo y neumotórax.

## Limitaciones
**Calibración y falsos positivos.** El entrenamiento usa `pos_weight` (hasta 30×) para las clases raras, lo que inflaba los scores; Platt por clase lo corrige, así que los porcentajes se acercan a la frecuencia real. Aun con especificidad ≥ 90 % por clase, con 14 patologías una radiografía sana muestra de media ~2 alertas; el modelo sigue siendo mediocre en casos concretos (AUC 0.82) y la primera opción solo acierta en una minoría de casos. Etiquetas NIH extraídas automáticamente de informes (ruido conocido); un solo dataset/institución y **sin validación externa**; no se ajustaron hiperparámetros por modelo (p. ej. ConvNeXt con el mismo lr que DenseNet podría estar infraoptimizado).

**Localización.** Grad-CAM++ indica dónde mira el modelo, no es una segmentación. Se validó contra las 984 cajas anotadas de NIH (sección anterior): útil como orientación para neumonía, infiltrado, derrame, masa y atelectasia; **inútil para nódulo y neumotórax**; con IoU ≥ 0.5 en solo el 13 % de los casos. La capa objetivo de DenseNet (`denseblock4`) se eligió **antes** de esa validación, inspeccionando 12 casos de muestra (con `denseblock3` los mapas eran demasiado puntiagudos), no por una métrica de localización; no se reelegió después a la vista de los resultados.

**Despliegue.** El pico de memoria medido en CPU para el pipeline completo es ~600 MB (sin contar Streamlit).

