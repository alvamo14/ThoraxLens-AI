# Despliegue y casos de muestra

> Parte de [ThoraxLens-AI](../README.md).

## Streamlit Community Cloud
1. En [share.streamlit.io](https://share.streamlit.io) → *Create app* → *Deploy a public app from GitHub*: repositorio `alvamo14/ThoraxLens-AI`, rama `main`, *Main file path* `app/streamlit_app.py`.
2. *Advanced settings* → Python 3.12 o superior (probado con 3.12 y 3.14, que es el valor por defecto actual de Cloud).
3. *Deploy*. La primera construcción tarda unos minutos (instala `torch 2.9.1+cpu`, ~200 MB); las siguientes arrancan en segundos. La configuración del servidor está en [`.streamlit/config.toml`](../.streamlit/config.toml).

Las dependencias salen de [`requirements-streamlit.txt`](../requirements-streamlit.txt) (torch CPU-only desde el índice `whl/cpu`; con rangos y no versiones exactas porque torch 2.5.x no tiene wheels para Python 3.13+, y sin ese índice se bajaría el wheel CUDA de ~900 MB). `app/requirements.txt` solo lo referencia con `-r`.

**Verificado antes de publicar** (entorno virgen con exactamente esas dependencias: Python 3.14, torch 2.9.1+cpu, numpy 2.5.5, streamlit 1.68): el ensemble carga en ~0,5 s, un análisis completo (predicción + MC-Dropout + Grad-CAM++) tarda ~1,4 s con 2 hilos, `streamlit.testing.AppTest` no produce excepciones y la app se renderizó en un navegador real sin errores de consola. **No se ha ejecutado todavía en los servidores de Streamlit Cloud**: el límite de 1 GB de RAM solo se ha medido localmente (~600 MB de pico sin contar Streamlit). Si Cloud se quedara sin memoria, la salida es desactivar MC-Dropout por defecto o servir solo el miembro DenseNet (`Predictor.from_checkpoint("models/densenet121_320.pt")`).

## Casos de muestra
`data/sample/` tiene **76 radiografías reales del test oficial** (512×512): 15 elegidas al entrenar (3 sanas y casi una por patología) y 61 añadidas con [`thoraxlens.samples`](../src/thoraxlens/samples.py): **4 al azar por cada una de las 14 patologías y 5 sanas**, con semilla fija, preferencia por imágenes de una sola etiqueta, un solo paciente por imagen y sin repetir paciente con los casos anteriores. La elección **no mira las predicciones del modelo**, así que la demo enseña aciertos y fallos. Como orientación (no es una validación; las métricas son las del test completo): con el punto de operación por defecto el modelo marca alguna de las patologías reales en 49 de las 68 radiografías patológicas y da ~2 alertas por radiografía sana.

Para regenerar o ampliar (necesita el dataset, p. ej. en un notebook de Kaggle): `python -m thoraxlens.samples --root <NIH> --out nuevas --existing data/sample/metadata.csv --per-class 4 --healthy 5`.

