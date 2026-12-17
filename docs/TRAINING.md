# Entrenamiento y reproducción

> Parte de [ThoraxLens-AI](../README.md).

## Entrenar en Kaggle
1. Nuevo Notebook → **Add Input** → dataset *NIH Chest X-rays* (`nih-chest-xrays/data`).
2. *Settings*: **Accelerator = GPU T4 x2 (o P100)**, **Internet = ON** (pesos ImageNet).
3. Pega **todo** [`notebooks/train_kaggle.py`](../notebooks/train_kaggle.py) en una celda y ejecútala. Medido en Kaggle: la caché de las 112.120 imágenes tarda ~35 min (una sola vez; si añades como *input* el output de una ejecución anterior se reutiliza). El script imprime el img/s a los 50 pasos para que sepas enseguida cuánto durará cada época.
4. Descarga `/kaggle/working/thoraxlens_artifacts.zip`.

**Reproducir la selección y construir el ensemble** (con los `logits.npz` y checkpoints descargados de cada ejecución):
```bash
uv run python -m thoraxlens.compare d224=… d320=… cnx=… --baseline d224 --bootstrap 1000 --meta-dir <carpeta con Data_Entry_2017.csv + listas> --out reports/model_selection.json
uv run python -m thoraxlens.ensemble --member d320=out_d320/logits.npz,out_d320/best_model.pt --member cnx=out_cnx/logits.npz,out_cnx/best_model.pt
```
(`reports/candidates/` ya incluye los logits de los tres candidatos, así que `compare` se puede ejecutar sin Kaggle). `ensemble` guarda los pesos de ConvNeXt en fp16 (≈ 53 MB, bajo el límite de 100 MB de GitHub); al cargar se convierten a fp32 (diferencia máxima de logit medida: 0,003).

**Recalibrar sin reentrenar.** Con `RECALIBRATE_FROM` (al final del script) apuntando a un checkpoint subido como *Kaggle Model*, el mismo script solo recalcula Platt, puntos de operación y métricas sobre val/test (~15 min, sin internet) y exporta además `logits.npz`. Con ese fichero los umbrales se pueden reajustar en local, sin dataset ni GPU:
```bash
uv run python -m thoraxlens.refit     # modelo único: lee reports/logits.npz y reescribe el checkpoint indicado y reports/metrics.json
# ensemble: basta con volver a ejecutar thoraxlens.ensemble
```

## Artefactos en el repo
```text
models/ensemble.json                 especificación del ensemble (z-score, Platt, puntos de operación)
models/densenet121_320.pt            ~27 MB
models/convnext_tiny_256.pt          ~53 MB (fp16)
data/sample/                         76 radiografías reales de test + metadata.csv
reports/{metrics.json,roc_curves.png,logits.npz,model_selection.json,candidates/}
```
Después `uv run streamlit run app/streamlit_app.py` y elige un caso de muestra.

