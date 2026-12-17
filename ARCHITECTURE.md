# ARCHITECTURE — ThoraxLens-AI

Detección multi-etiqueta de 14 patologías torácicas (NIH ChestX-ray14) + Grad-CAM++ 2D + bounding boxes.
**Herramienta de investigación/educativa, no producto sanitario.**

## Flujo híbrido
- **Entrenar** (112.120 imgs): Kaggle GPU con `notebooks/train_kaggle.py` (autocontenido, pegar en UNA celda).
- **Inferir / testear / app**: local (Windows CPU) y Streamlit Community Cloud (1 GB RAM).
- Cada candidato se entrena una vez en Kaggle y exporta `best_model.pt` + `logits.npz` (val+test). Luego, en local:
  `thoraxlens.compare` elige por AUC de validación y `thoraxlens.ensemble` genera `models/ensemble.json`.
- Artefactos → repo: `models/` (miembros + `ensemble.json`), `sample_test/*` → `data/sample/`,
  `reports/` (`metrics.json`, `roc_curves.png`, `model_selection.json`, `candidates/`).

## Comandos (uv)
```
uv sync --extra dev --extra app     # make setup   (torch CPU vía índice pytorch-cpu)
uv run pytest                       # make test    (datos sintéticos, no requiere checkpoint)
uv run ruff check src tests app notebooks   # make lint
uv run streamlit run app/streamlit_app.py   # make app
uv run python -m thoraxlens.train --config configs/config.yaml   # entrenamiento local (datos en data/nih)
```
`make` no existe en Windows nativo: usar Git Bash/WSL o ejecutar los comandos directamente.

## Arquitectura (`src/thoraxlens/`)
| Módulo | Responsabilidad |
|---|---|
| `config.py` | Carga `configs/config.yaml` → dataclasses tipadas + `validate()`. Rechaza claves desconocidas. |
| `dataset.py` | I/O PNG/JPG/DICOM, CLAHE, normalización, augmentation, **split por Patient ID**, `ChestXrayDataset`. |
| `model.py` | `ThoraxNet` (DenseNet-121 / ConvNeXt-Tiny + Dropout + Linear), `mc_predict`, checkpoints. |
| `train.py` | AMP, `BCEWithLogitsLoss(pos_weight)`, warm-up+cosine, EMA, early stopping, Platt + puntos de operación en val. |
| `evaluate.py` | Macro/per-class AUC, temperature y Platt por clase, puntos de operación (Youden, F1 máx., especificidad ≥ 90 %), ROC. |
| `refit.py` | Reajusta Platt + puntos de operación en local desde `reports/logits.npz` (sin dataset ni GPU). |
| `explain.py` | Grad-CAM++ en PyTorch puro (hooks), `extract_boxes` (OpenCV), `overlay_heatmap`. |
| `inference.py` | `Predictor` (1 modelo o ensemble): z-score + media de logits → Platt por clase (temperatura si no hay) → score, riesgo, MC-Dropout, CAM promediado entre miembros, boxes. |
| `ensemble.py` | Construye `models/ensemble.json` (mu/sd por miembro, Platt, puntos de operación) solo con logits de validación; convierte checkpoints grandes a fp16. |
| `compare.py` | Elige candidatos por AUC de validación; bootstrap pareado → `reports/model_selection.json`. Con `--meta-dir` reconstruye el split desde los metadatos de NIH, lo verifica contra las etiquetas guardadas y remuestrea **pacientes**. |
| `localization.py` | Evalúa las cajas de Grad-CAM++ contra `BBox_List_2017.csv` de NIH (IoU, pointing game, energía) con control nulo e IC por paciente → `reports/localization.json`. |

## Convenciones (no romper)
1. **Nada hardcodeado**: clases, rutas, umbrales, hiperparámetros → `configs/config.yaml`.
2. **Cero data leakage**: split SIEMPRE agrupado por `Patient ID`; listas oficiales NIH respetadas;
   `assert_no_leakage` + `tests/test_leakage.py`. Calibración y umbrales se ajustan en **val**, test se toca una vez.
3. **Checkpoint autodescriptivo** (solo tensores + tipos básicos, `torch.load(weights_only=True)`):
   `state_dict, backbone, classes, img_size, mean, std, clahe, thresholds, temperature, platt{a,b}, operating_points{youden,f1,spec90}, ...`.
   `Predictor.from_checkpoint` lo trata como fuente de verdad (no la config) para arquitectura/preproceso.
4. **`train_kaggle.py` duplica a propósito** el modelo y el pipeline (debe ser autocontenido). Si cambias
   `ThoraxNet` (nombres de submódulos = claves del state_dict) cámbialo en AMBOS sitios; `tests/test_train_smoke.py`
   y la carga del checkpoint en `Predictor` detectan incompatibilidades. Lo mismo vale para el **split**:
   `dataset.patient_level_split` reproduce exactamente el de `train_kaggle.make_splits` (`tests/test_leakage.py` lo fija);
   si cambias uno, cambia el otro o los logits dejarán de corresponder al split local.
5. `hflip` desactivado por defecto: voltear una radiografía coloca el corazón en el lado equivocado.
6. La app no debe importar sklearn/matplotlib (límite 1 GB): `evaluate.py` los importa dentro de funciones.
7. Grad-CAM++ puede devolver un mapa todo ceros (ReLU sin evidencia positiva): es válido, no es un bug.
8. **Ensemble** (`thoraxlens-ensemble-v1`): JSON + un checkpoint por miembro (ConvNeXt en fp16, se carga como fp32).
   Todo lo que no son pesos (mu/sd, Platt, umbrales) se ajusta SOLO con logits de validación; cada miembro ve
   la imagen a su propia resolución. `Predictor.from_checkpoint` despacha por extensión (`.json` = ensemble).
9. **Grad-CAM++ trunca el grafo de autograd** en la capa objetivo (el hook devuelve un leaf): resultado idéntico
   (test de equivalencia) con mucha menos memoria. No ejecutes la red con autograd completo en la app (1 GB RAM).
10. Regla de selección de modelo: mayor macro-AUC de VALIDACIÓN, fijada antes de mirar el test; el test solo se
   reporta. No cambies la regla a posteriori.
11. Dependencias de Streamlit Cloud: `requirements-streamlit.txt` (torch `+cpu` fijado; sin la etiqueta `+cpu`
   pip instalaría el wheel CUDA de PyPI, ~900 MB). `app/requirements.txt` solo lo referencia.

## Tests
`tests/test_leakage.py`, `test_preprocessing.py` (gris/RGB/JPG/16-bit/DICOM sintético), `test_model_and_cam.py`
(forward, MC-Dropout, Grad-CAM++ incl. equivalencia con la versión de grafo completo, boxes, checkpoint, Predictor),
`test_metrics.py`, `test_ensemble.py` (fórmula del ensemble, fp16, resoluciones por miembro, bootstrap), `test_localization.py`
(IoU, pointing game, energía, IC por paciente), `test_train_smoke.py`.
