<h1 align="center">🫁 ThoraxLens-AI</h1>

<p align="center">
Detección <b>multi-etiqueta</b> de 14 patologías torácicas en radiografías (NIH ChestX-ray14)<br>
con <b>Grad-CAM++</b> en PyTorch puro, localización por <i>bounding boxes</i> y un dashboard en Streamlit.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c">
  <img alt="Dataset" src="https://img.shields.io/badge/dataset-NIH%20ChestX--ray14-informational">
  <img alt="Macro-AUC" src="https://img.shields.io/badge/Macro--AUC%20(test)-0.827-brightgreen">
  <img alt="Lint" src="https://img.shields.io/badge/lint-ruff-261230">
  <a href="https://github.com/alvamo14/ThoraxLens-AI/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/alvamo14/ThoraxLens-AI/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
  <a href="https://thoraxlens-ai.streamlit.app/"><img alt="Demo" src="https://img.shields.io/badge/demo-en%20vivo-ff4b4b?logo=streamlit&logoColor=white"></a>
</p>

<p align="center"><b><a href="https://thoraxlens-ai.streamlit.app/">Probar la demo en vivo →</a></b> (la primera carga puede tardar unos segundos si la app estaba dormida)</p>

> ⚠️ **Aviso médico.** Proyecto de investigación y educativo. No es un producto sanitario, no está validado clínicamente y no debe usarse para diagnosticar ni decidir sobre pacientes.

<p align="center"><img src="docs/ui_desktop.png" alt="Dashboard en escritorio" width="68%"> &nbsp; <img src="docs/ui_mobile_1.png" alt="Móvil: radiografía" width="14%"> <img src="docs/ui_mobile_2.png" alt="Móvil: resultado" width="14%"></p>

## Qué hace

- Clasifica **14 hallazgos** de NIH ChestX-ray14 y destaca los 6 de mayor impacto en urgencias.
- **Ensemble de dos redes** (DenseNet-121 a 320 px + ConvNeXt-Tiny a 256 px) elegido con una regla fijada de antemano sobre validación.
- **Grad-CAM++ 2D** propio (hooks, sin librerías externas) + **bounding boxes** sobre el mapa de calor, **validadas contra las 984 cajas anotadas por radiólogos** de NIH.
- **Score calibrado por clase** (Platt) con tres puntos de operación (especificidad ≥ 90 %, F1 máximo, Youden), semáforo de riesgo e **incertidumbre** por MC-Dropout.
- Lectura de **PNG / JPG / DICOM**, filtro CLAHE opcional, 76 casos reales de test incluidos.
- Dashboard responsive de dos tarjetas (radiografía → resultado), sin scroll, escritorio y móvil.

## Resultados

Evaluado **una sola vez** sobre el test oficial de NIH (25.596 radiografías, pacientes disjuntos de train/val):

| Métrica | Valor |
|---|---|
| **Macro-AUC (test)** | **0.827** (IC95 por paciente [0.821, 0.833]) |
| Mejor patología (AUC) | Emphysema 0.937 · Hernia 0.906 · Cardiomegaly 0.902 · Pneumothorax 0.879 |
| Localización: pointing game | **54 %** frente a 27 % de un control nulo |
| Localización: IoU medio | **0.26** frente a 0.11 del nulo |

Los IC son bootstrap **por paciente**, y la comparación entre candidatos es pareada. Lo que **no** funciona también se publica: las cajas de *Pneumothorax* y *Nodule* no son fiables. Todo el detalle (tabla por clase, puntos de operación, localización por patología) está en [`docs/RESULTS.md`](docs/RESULTS.md).

## Arquitectura

```mermaid
flowchart LR
    K["Kaggle GPU T4<br/>notebooks/train_kaggle.py<br/>split por Patient ID · AMP · EMA"] --> L["logits.npz + best_model.pt<br/>(val + test)"]
    L --> C["compare.py<br/>elige por AUC de validación"]
    C --> E["ensemble.py<br/>z-score + Platt + umbrales<br/>(solo validación)"]
    E --> J[("models/ensemble.json")]
    J --> P["inference.py<br/>logits → score calibrado<br/>MC-Dropout · Grad-CAM++ · boxes"]
    P --> A["app/streamlit_app.py<br/>dashboard"]
```

Se entrena una vez por candidato en Kaggle; la inferencia, los tests y la app corren en CPU (local y Streamlit Cloud, 1 GB de RAM). Convenciones y módulos: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Rigor: cero data leakage

Las radiografías de un mismo paciente nunca se reparten entre splits: se respetan las listas oficiales de NIH y `train_val` se subdivide **por Patient ID** (`tests/test_leakage.py` exige intersección vacía). Calibración y umbrales se ajustan solo en validación, el test se evalúa una vez y la regla de selección de modelo se fijó antes de mirarlo. Más en [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Inicio rápido

El repo incluye los pesos entrenados (`models/`, ~80 MB) y 76 radiografías reales del test (`data/sample/`):

```bash
git clone https://github.com/alvamo14/ThoraxLens-AI.git && cd ThoraxLens-AI
uv sync --extra dev --extra app
uv run streamlit run app/streamlit_app.py
```

```bash
uv run pytest                                # 70 tests con datos sintéticos
uv run ruff check src tests app notebooks    # lint
```

Sin `make` en Windows nativo, usa estos comandos directamente (o Git Bash/WSL con el `Makefile`).

## Estructura

```
configs/config.yaml        clases, rutas, umbrales e hiperparámetros (nada hardcodeado)
src/thoraxlens/            dataset · model · train · evaluate · explain · inference
                           compare · ensemble · refit · localization · samples
app/streamlit_app.py       dashboard
notebooks/train_kaggle.py  entrenamiento autocontenido (una celda de Kaggle)
tests/                     pytest con datos sintéticos
models/ · reports/ · data/sample/    artefactos desplegables, métricas y casos de muestra
docs/                      metodología, resultados, entrenamiento y despliegue
```

## Documentación

| Documento | Contenido |
|---|---|
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | Protocolo sin leakage, selección de modelo, mejoras y limitaciones |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Métricas por patología, puntos de operación, validación de localización |
| [`docs/TRAINING.md`](docs/TRAINING.md) | Entrenar en Kaggle, reproducir la selección y el ensemble, recalibrar |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Streamlit Community Cloud y casos de muestra |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) | Módulos, convenciones y flujo de trabajo |

## Limitaciones

Etiquetas NIH extraídas automáticamente de informes (ruido conocido), un solo dataset y **sin validación externa**. Con 14 patologías una radiografía sana muestra de media ~2 alertas aun con especificidad ≥ 90 % por clase. Grad-CAM++ orienta, no segmenta (IoU ≥ 0.5 solo en el 13 % de los casos). Ver [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md#limitaciones).

## Datos, licencia y citas

- **Datos:** NIH ChestX-ray14 (112.120 radiografías, 30.805 pacientes, CC0). X. Wang et al., *ChestX-ray8*, CVPR 2017.
- **Métodos:** DenseNet-121 (Huang 2017), ConvNeXt (Liu 2022), Grad-CAM++ (Chattopadhay 2018), Platt scaling (1999), MC-Dropout (Gal & Ghahramani 2016).
- **Licencia:** código y pesos bajo [MIT](LICENSE). **Cita:** [`CITATION.cff`](CITATION.cff) (botón *Cite this repository* de GitHub).
