# Guía de contribución

Reglas del proyecto; cualquier cambio debe respetarlas. El detalle de módulos y convenciones está en [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Estándar de código
- Python 3.10+ con *type hints*, modular, sin notebooks en `src/`. Formato y lint con `ruff`.
- Sin `TODO`s ni código muerto.

## Reglas de ingeniería ML
1. **Cero data leakage.** Split siempre agrupado por `Patient ID`, respetando las listas oficiales de NIH.
   Calibración y umbrales se ajustan solo en validación; el test se toca una vez.
2. **Guiado por configuración.** Clases, rutas, umbrales e hiperparámetros viven en `configs/config.yaml`.
3. **Selección de modelo fijada de antemano:** mayor macro-AUC de validación. No se cambia la regla a posteriori.
4. **Tests** para todo módulo crítico (datos, modelo, calibración, localización) con datos sintéticos.
5. `train_kaggle.py` duplica a propósito el modelo y el split: si cambias uno, cambia el otro.

## Flujo de trabajo
```bash
uv sync --extra dev --extra app
uv run ruff check src tests app notebooks
uv run pytest
```
Ambos deben pasar en verde antes de proponer un cambio (los ejecuta también el CI). Las métricas publicadas
deben salir de los scripts del repo sobre el test oficial, nunca editarse a mano.
