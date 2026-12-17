"""ThoraxLens-AI — clinical decision-support dashboard (research / educational use only).

Run locally:   uv run streamlit run app/streamlit_app.py
Deploy:        Streamlit Community Cloud, main file ``app/streamlit_app.py``,
               dependencies from ``requirements-streamlit.txt``.

Two numbered cards, the same on every device:  1 · Radiografía (pick a case, one image, map on/off)
and  2 · Resultado (one plain headline + the 14 scores).  Desktop shows them side by side; phones get
them as two tabs (decided from the user agent; override with ``?layout=mobile`` / ``?layout=desktop``).
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets Streamlit Cloud import the package without installing it

from thoraxlens.config import load_config  # noqa: E402
from thoraxlens.dataset import load_image  # noqa: E402
from thoraxlens.explain import extract_boxes, overlay_heatmap  # noqa: E402
from thoraxlens.inference import RISK_HIGH, RISK_LOW, RISK_MEDIUM, Predictor  # noqa: E402

st.set_page_config(page_title="ThoraxLens-AI", page_icon="🫁", layout="wide", initial_sidebar_state="collapsed")

OP_LABELS = {
    "spec90": ("Pocas falsas alarmas", "especificidad ≥ 90 % en validación"),
    "f1": ("Equilibrado", "el umbral que maximiza el F1 en validación; el más estricto"),
    "youden": ("No perder casos", "umbral de Youden: máxima sensibilidad, muchas falsas alarmas"),
}
BAR = {RISK_LOW: "#cbd5e1", RISK_MEDIUM: "#f59e0b", RISK_HIGH: "#dc2626"}
SRC_SAMPLES, SRC_UPLOAD = "Casos de muestra", "Subir la mía"
VIEW_MAP, VIEW_RAW = "Mapa", "Original"

CSS = """
<style>
:root{--bg:#f2f5f9;--card:#fff;--line:#e2e8f0;--text:#0f172a;--muted:#64748b;--accent:#0f766e;--accent2:#14b8a6;
      --red:#dc2626;--amber:#f59e0b;--green:#16a34a;--ease:cubic-bezier(.2,.8,.2,1);
      --S:clamp(240px,calc(100dvh - 414px),600px);--rh:clamp(22px,calc((var(--S) + 58px)/14),34px)}
@media (max-width:760px){:root{--S:clamp(200px,min(calc(100dvh - 446px),calc(100vw - 56px)),420px);
      --rh:clamp(20px,calc((100dvh - 376px)/14),32px)}}
html,body,[data-testid="stApp"]{background:var(--bg)}
header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],footer,#MainMenu,
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none!important}
.block-container,[data-testid="stMainBlockContainer"]{padding:.8rem 1.2rem .5rem!important;max-width:1280px}
[data-testid="stVerticalBlock"]{gap:.6rem}

/* ---- motion (CSS only; off for reduced-motion) */
@keyframes up{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
@keyframes pop{from{opacity:0;transform:scale(.98)}to{opacity:1;transform:none}}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(220,38,38,.45)}100%{box-shadow:0 0 0 10px rgba(220,38,38,0)}}
.tl-card,.tl-head{animation:up .45s var(--ease) both}
.tl-stage img{animation:pop .5s var(--ease) both}
.tl-r{animation:up .4s var(--ease) both;animation-delay:calc(var(--i)*18ms)}
.tl-r .bar b{transform-origin:left;animation:grow .7s var(--ease) both;animation-delay:calc(var(--i)*18ms + 100ms)}
.tl-headline .ic.warn{animation:pulse 1.8s infinite}
[data-baseweb="tab-panel"]{animation:up .3s var(--ease) both}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}

/* ---- header */
.tl-head{display:flex;align-items:center;gap:.7rem;min-height:46px}
.tl-logo{font-size:1.7rem;line-height:1}
.tl-title{font-weight:800;font-size:1.3rem;letter-spacing:-.02em;line-height:1.1}
.tl-title span{color:var(--accent)}
.tl-sub{color:var(--muted);font-size:.78rem;line-height:1.3}

/* ---- cards (same look for the native container and the HTML card) */
[data-testid="stVerticalBlockBorderWrapper"]:has(.tl-card-marker),.tl-card{background:var(--card);
  border:1px solid var(--line)!important;border-radius:18px;
  box-shadow:0 1px 2px rgba(15,23,42,.04),0 10px 28px rgba(15,23,42,.06);padding:1rem 1.1rem}
.tl-card-marker{display:none}
.tl-ct{display:flex;align-items:center;gap:.55rem;font-weight:750;font-size:1rem;margin-bottom:.1rem}
.tl-ct i{display:inline-grid;place-items:center;width:24px;height:24px;border-radius:50%;background:var(--accent);
         color:#fff;font-style:normal;font-size:.8rem;font-weight:700}
[data-testid="stWidgetLabel"] p{font-size:.7rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;
  color:var(--muted)}
[data-baseweb="select"]>div{min-height:44px;border-radius:12px;background:#f8fafc;border-color:var(--line)}
[data-baseweb="select"]>div:hover{border-color:var(--accent)}
[data-testid="stPopover"] button{min-height:44px;border-radius:12px;background:var(--card);border:1px solid var(--line);
  font-weight:600}
[data-testid="stPopover"] button:hover{border-color:var(--accent);color:var(--accent)}
button{transition:transform .15s var(--ease),border-color .2s,color .2s}
button:active{transform:scale(.97)}
[data-testid="stSegmentedControl"] button{min-height:44px}
[data-testid="stFileUploaderDropzone"]{flex-direction:column;align-items:center;justify-content:center;gap:.55rem;min-height:104px;
  border-radius:14px;border:2px dashed #5eead4;background:#f0fdfa;padding:.8rem;text-align:center;
  transition:background .2s,border-color .2s}
[data-testid="stFileUploaderDropzone"]:hover{background:#ccfbf1;border-color:var(--accent)}
[data-testid="stFileUploaderDropzone"]::before{content:"Arrastra aquí tu radiografía";font-weight:700;color:var(--text)}
[data-testid="stFileUploaderDropzoneInstructions"]{display:none}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]{background:var(--accent);border:0;
  border-radius:10px;padding:.45rem 1.1rem;min-height:40px}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]>*{display:none!important}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::after{content:"o elige un archivo";
  font-size:.88rem;color:#fff;font-weight:600}
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"]){flex-direction:row;min-height:0;padding:.35rem .6rem;
  border:1px solid var(--line);background:#fff}
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"])::before{display:none}
.tl-up{display:flex;flex-direction:column;gap:.15rem;margin:.1rem 0 .2rem}
.tl-up b{font-size:.95rem}.tl-up span{font-size:.78rem;color:var(--muted);line-height:1.35}
[data-baseweb="tab-list"]{gap:.4rem;border-bottom:1px solid var(--line)}
[data-baseweb="tab"]{height:46px;font-weight:700;padding:0 1rem}
[data-baseweb="tab-highlight"]{background:var(--accent)!important;height:3px!important}

/* ---- image stage */
.tl-stage{height:var(--S);background:#0b1220;border-radius:14px;display:grid;place-items:center;overflow:hidden;
  margin:.2rem 0 .1rem}
.tl-stage img{display:block;width:100%;height:var(--S);object-fit:contain}
.tl-note{margin:.45rem 0 .25rem;display:flex;justify-content:space-between;align-items:center;gap:.6rem;flex-wrap:wrap;font-size:.8rem;
         color:var(--muted);line-height:1.35}
.tl-note b{color:var(--text)}
.tl-chip{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.72rem;font-weight:650;white-space:nowrap;
         background:#f1f5f9;color:var(--muted)}
.tl-chip.good{background:#dcfce7;color:#166534}.tl-chip.bad{background:#fee2e2;color:#991b1b}

/* ---- result card */
.tl-headline{display:flex;gap:.8rem;align-items:center;padding:.8rem .9rem;border-radius:14px;margin:.5rem 0 .6rem;
             background:#f0fdf4;border:1px solid #bbf7d0}
.tl-headline.warn{background:#fef2f2;border-color:#fecaca}
.tl-headline .ic{flex:none;width:38px;height:38px;border-radius:50%;display:grid;place-items:center;color:#fff;
                 font-weight:800;font-size:1.15rem;background:var(--green)}
.tl-headline .ic.warn{background:var(--red)}
.tl-headline b{display:block;font-size:1.08rem;line-height:1.2}
.tl-headline small{color:var(--muted);font-size:.8rem;line-height:1.3;display:block}
.tl-g{font-size:.66rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:.5rem 0 .15rem}
.tl-r{display:grid;grid-template-columns:8.6rem 1fr 3.1rem;align-items:center;gap:.6rem;height:var(--rh);padding:0 .45rem;
      border-radius:9px;transition:background .2s}
.tl-r:hover{background:#f1f5f9}
.tl-r.sel{background:#ecfdf5;box-shadow:inset 3px 0 0 var(--accent)}
.tl-r .n{font-size:.88rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tl-r.hit .n{font-weight:750}
.tl-r .bar{position:relative;height:10px;background:#eef2f7;border-radius:6px}
.tl-r .bar b{display:block;height:100%;border-radius:6px}
.tl-r .bar u{position:absolute;top:-3px;width:2px;height:16px;background:var(--text);border-radius:1px;text-decoration:none}
.tl-r .bar s{position:absolute;top:3px;height:4px;background:rgba(15,23,42,.28);border-radius:2px;text-decoration:none}
.tl-r .v{font-size:.86rem;text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
.tl-r.hit .v{color:var(--red);font-weight:800}
.tl-foot{margin-top:.55rem;padding-top:.55rem;border-top:1px solid var(--line);color:var(--muted);font-size:.74rem;
         line-height:1.4}
.tl-empty{border:2px dashed #cbd5e1;border-radius:16px;padding:2rem 1rem;text-align:center;color:var(--muted);
          background:var(--card)}
.tl-empty b{display:block;color:var(--text);font-size:1.05rem;margin-bottom:.25rem}

@media (max-height:700px){.tl-headline small,.tl-g{display:none}.tl-headline{margin:.3rem 0}}
@media (max-width:760px){
  .block-container,[data-testid="stMainBlockContainer"]{padding:.55rem .65rem .3rem!important}
  [data-testid="stHorizontalBlock"]:has([data-testid="stPopover"]){flex-wrap:nowrap!important;gap:.4rem!important}
  [data-testid="stColumn"]{min-width:0!important}
  .tl-title{font-size:1.15rem}.tl-sub{font-size:.7rem}.tl-logo{font-size:1.5rem}
  .tl-card,[data-testid="stVerticalBlockBorderWrapper"]:has(.tl-card-marker){padding:.8rem .85rem;border-radius:16px}
  .tl-r{grid-template-columns:7.6rem 1fr 2.7rem;gap:.4rem}.tl-r .n{font-size:.84rem}.tl-foot .x{display:none}
  [data-testid="stPopover"] button p{display:none}
}
</style>
"""


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Cargando modelo…")
def get_predictor(model_path: str, mtime: float, demo: bool) -> Predictor:
    """Load the checkpoint once per process (``mtime`` busts the cache when the file changes)."""
    cfg = load_config()
    return Predictor.untrained(cfg) if demo else Predictor.from_checkpoint(model_path, cfg)


@st.cache_data(show_spinner="Analizando radiografía…", max_entries=32)
def run_prediction(_pred: Predictor, key: str, gray: np.ndarray, clahe: bool, mc: int, op: str):
    return _pred.predict(gray, use_clahe=clahe, mc_samples=mc, operating_point=op)


@st.cache_data(show_spinner="Calculando mapa de calor…", max_entries=64)
def run_cam(_pred: Predictor, key: str, gray: np.ndarray, clahe: bool, name: str) -> np.ndarray:
    return _pred.predict(gray, use_clahe=clahe, cam_classes=[name]).heatmaps[name]


@st.cache_data(show_spinner=False)
def get_test_auc() -> float | None:
    try:
        return float(json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))["macro_auc"])
    except (OSError, KeyError, ValueError):
        return None


# --------------------------------------------------------------------------- HTML helpers
def is_mobile() -> bool:
    forced = st.query_params.get("layout")
    if forced in ("mobile", "desktop"):
        return forced == "mobile"
    try:
        return bool(re.search(r"Mobi|Android|iPhone|iPod", st.context.headers.get("User-Agent", "")))
    except Exception:  # noqa: BLE001  (no request context, e.g. in tests)
        return False


def data_uri(img: np.ndarray) -> str:
    rgb = img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def pretty(name: str) -> str:
    return name.replace("_", " ")


def stage(img: np.ndarray, alt: str) -> str:
    return f'<div class="tl-stage"><img alt="{html.escape(alt)}" src="{data_uri(img)}"></div>'


def card_title(n: int, text: str) -> str:
    return f'<div class="tl-ct"><i>{n}</i>{text}</div>'


def reliability(name: str, cfg) -> tuple[str, str, str]:
    if name in cfg.explain.localization_unreliable:
        return "bad", "⚠ Ubicación poco fiable", ("Contra las cajas anotadas por NIH acierta casi como el azar "
                                                 "(lesión pequeña o periférica). Úsala solo como ilustración.")
    if name in cfg.explain.localization_validated:
        return "good", "✓ Ubicación validada", "Comprobada contra las cajas anotadas por radiólogos de NIH."
    return "", "Ubicación sin validar", "NIH no publica cajas anotadas para esta patología."


def image_note(sel, view: str, cfg, n_boxes: int) -> str:
    cls, label, tip = reliability(sel.name, cfg)
    if view == VIEW_RAW:
        left = "Radiografía original, sin marcas."
    else:
        regions = f", {n_boxes} recuadro(s)" if n_boxes else ""
        left = f"Mapa de <b>{pretty(sel.name)}</b>: en rojo, donde más se fija el modelo{regions}."
    return (f'<div class="tl-note"><span>{left}</span>'
            f'<span class="tl-chip {cls}" title="{html.escape(tip)}">{label}</span></div>')


def result_rows(results, selected: str, details: bool) -> str:
    out, i = [], 0
    ordered = sorted(results, key=lambda r: -r.prob)
    for title, group in (("★ Prioritarias en urgencias", [r for r in ordered if r.priority]),
                         ("Otras patologías", [r for r in ordered if not r.priority])):
        out.append(f'<div class="tl-g">{title}</div>')
        for r in group:
            extra = ""
            if details:
                extra = f'<u style="left:{r.threshold * 100:.1f}%" title="umbral {r.threshold * 100:.0f} %"></u>'
                if r.uncertainty is not None:
                    lo, hi = max(0.0, r.prob - 2 * r.uncertainty), min(1.0, r.prob + 2 * r.uncertainty)
                    extra += f'<s style="left:{lo * 100:.1f}%;width:{max(.8, (hi - lo) * 100):.1f}%"></s>'
            cls = ("hit" if r.positive else "") + (" sel" if r.name == selected else "")
            width = max(r.prob * 100, 1.5)
            out.append(
                f'<div class="tl-r {cls}" style="--i:{i}" title="umbral de alerta: {r.threshold * 100:.0f} %">'
                f'<span class="n">{pretty(r.name)}</span>'
                f'<span class="bar"><b style="width:{width:.1f}%;background:{BAR[r.risk]}"></b>{extra}</span>'
                f'<span class="v">{r.prob * 100:.0f}%</span></div>'
            )
            i += 1
    return "".join(out)


def result_card(pred, selected: str, details: bool, mobile: bool) -> str:
    flagged = sorted((r for r in pred.results if r.positive), key=lambda r: (not r.priority, -r.prob))
    if flagged:
        n = len(flagged)
        names = ", ".join(pretty(r.name) for r in flagged[:3]) + (f" y {n - 3} más" if n > 3 else "")
        plural = "s" if n > 1 else ""
        head = (f'<div class="tl-headline warn"><span class="ic warn">!</span><div><b>'
                f"{n} posible{plural} hallazgo{plural}</b>"
                f"<small>{names}. En rojo en la lista.</small></div></div>")
    else:
        head = ('<div class="tl-headline"><span class="ic">✓</span><div><b>Sin hallazgos</b>'
                "<small>Ninguna patología supera su umbral de alerta.</small></div></div>")
    legend = "<br>Línea negra: umbral de alerta · banda gris: incertidumbre (±2σ)." if details else ""
    foot = ('<div class="tl-foot">Los porcentajes son el <b>score del modelo</b>, no la probabilidad de tener la '
            "enfermedad. Rojo = supera su umbral · ámbar = cerca · gris = bajo."
            f'<span class="x"> Herramienta de investigación y educación: no diagnostica.</span>{legend}</div>')
    title = "" if mobile else card_title(2, "Resultado")
    return f'<div class="tl-card">{title}{head}{result_rows(pred.results, selected, details)}{foot}</div>'


def sample_cases(sample_dir: Path) -> pd.DataFrame:
    meta = sample_dir / "metadata.csv"
    if not meta.exists():
        return pd.DataFrame()
    df = pd.read_csv(meta)
    df = df[df["image"].map(lambda n: (sample_dir / n).exists())]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- page
cfg = load_config()
mobile = is_mobile()
st.markdown(CSS, unsafe_allow_html=True)

model_path = cfg.resolve(cfg.paths.model)
demo = False
if not model_path.exists():
    st.warning(
        f"No se encontró el modelo entrenado (`{model_path.relative_to(ROOT)}`). Entrénalo en Kaggle con "
        "`notebooks/train_kaggle.py` y construye `models/ensemble.json` (ver README)."
    )
    demo = st.checkbox("Modo demo con pesos ALEATORIOS (solo para probar la interfaz; sin valor clínico)")
    if not demo:
        st.stop()
predictor = get_predictor(str(model_path), model_path.stat().st_mtime if model_path.exists() else 0.0, demo)

# ---- header: brand + two buttons
h_brand, h_help, h_set = st.columns([6, 1, 1] if mobile else [9, 1.6, 1.6], gap="small", vertical_alignment="center")
SUBTITLE = ("Solo investigación · no diagnostica" if mobile else
            "Detección de 14 patologías torácicas con mapa de calor · solo investigación y educación · "
            "no es un producto sanitario")
h_brand.markdown(
    '<div class="tl-head"><span class="tl-logo">🫁</span><div><div class="tl-title">Thorax<span>Lens</span>-AI</div>'
    f'<div class="tl-sub">{SUBTITLE}</div></div></div>', unsafe_allow_html=True)

auc = get_test_auc()
with h_help.popover("Cómo leerlo", icon=":material/help:", use_container_width=True):
    st.markdown(
        "**1 · Elige una radiografía** de muestra o sube la tuya (PNG, JPG o DICOM).\n\n"
        "**2 · Mira el resultado.** Cada barra es el *score* del modelo para una patología. "
        "Si supera su umbral de alerta se marca en **rojo**.\n\n"
        "**3 · Mira dónde se fija.** El mapa de calor (Grad-CAM++) pinta de rojo las zonas que más pesan "
        "en esa patología; los recuadros marcan las regiones sospechosas. Es orientativo, no delimita la lesión.\n\n"
        "**Qué fiarse del mapa:** comprobado con cajas de radiólogos (NIH) para neumonía, infiltrado, derrame, "
        "masa, atelectasia y cardiomegalia. **No fiable** para nódulo y neumotórax."
        + (f"\n\n*{predictor.description}. Macro-AUC en test: {auc:.3f}.*" if auc and predictor.trained else "")
    )
    st.error("**Aviso médico.** Herramienta de investigación y educación. No es un producto sanitario, no está "
             "validada clínicamente y no debe usarse para diagnosticar ni decidir sobre pacientes.")

with h_set.popover("Ajustes", icon=":material/tune:", use_container_width=True):
    ops = [o for o in OP_LABELS if o in predictor.operating_points]
    op = st.radio("Cuánta alerta", ops, index=ops.index(predictor.default_operating_point),
                  format_func=lambda o: OP_LABELS[o][0],
                  help="Todos los umbrales se ajustaron en validación (nunca en test).")
    st.caption(f"Umbral: {OP_LABELS[op][1]}.")
    clahe = st.toggle("Realzar contraste (CLAHE)", value=cfg.preprocess.clahe.enabled)
    show_boxes = st.toggle("Dibujar recuadros en el mapa", value=True)
    cam_thr = st.slider("Tamaño de los recuadros", 0.30, 0.90, float(cfg.explain.cam_threshold), 0.05,
                        help="Nivel del mapa a partir del cual se dibuja un recuadro. Más alto = recuadros más pequeños.")
    alpha = st.slider("Intensidad del mapa", 0.1, 0.9, float(cfg.explain.overlay_alpha), 0.05)
    details = st.toggle("Detalles técnicos", value=False,
                        help="Añade el umbral de cada patología y la incertidumbre (Monte-Carlo Dropout) a las barras.")
    mc_samples = cfg.inference.mc_samples if details else 0

# ---- the two cards
if mobile:
    left, right = st.tabs(["Radiografía", "Resultado"])
else:
    left, right = st.columns([1.12, 1], gap="medium")

sample_dir = cfg.resolve(cfg.data.sample_dir)
cases = sample_cases(sample_dir)
gray, case_labels, key = None, None, ""

with left, st.container(border=True):
    st.markdown('<span class="tl-card-marker"></span>' + ("" if mobile else card_title(1, "Radiografía")),
                unsafe_allow_html=True)
    source = st.segmented_control("Origen", [SRC_SAMPLES, SRC_UPLOAD], default=SRC_SAMPLES, key="source",
                                  label_visibility="collapsed", width="stretch") or SRC_SAMPLES
    if not len(cases):
        source = SRC_UPLOAD
    if source == SRC_UPLOAD:
        if st.session_state.get("up_file") is None:
            st.markdown('<div class="tl-up"><b>Sube tu radiografía de tórax</b>'
                        "<span>PNG, JPG o DICOM (.dcm) · vista frontal · hasta 50 MB. Se analiza en memoria y la app "
                        "no la guarda; aun así, no subas imágenes con datos de pacientes reales.</span></div>",
                        unsafe_allow_html=True)
        up = st.file_uploader("Archivo", type=["png", "jpg", "jpeg", "dcm"], label_visibility="collapsed",
                              key="up_file")
        if up is not None:
            data = up.getvalue()
            try:
                gray, key = load_image(data, name=up.name), "upload:" + hashlib.md5(data).hexdigest()
            except Exception as exc:  # noqa: BLE001
                st.error(f"No se pudo leer la imagen: {exc}")
    else:
        choice = st.selectbox(
            "Elige un caso (puedes escribir para buscar)", range(len(cases)),
            format_func=lambda o: f"Caso {o + 1:02d} · {cases.at[o, 'finding_labels'].replace('|', ', ')}",
        )
        path = sample_dir / cases.at[choice, "image"]
        gray, case_labels, key = load_image(path), cases.at[choice, "finding_labels"], f"sample:{path.name}"

    if gray is not None:
        pred = run_prediction(predictor, key, gray, clahe, mc_samples, op)
        names = [r.name for r in pred.results]
        default = max(pred.results, key=lambda r: r.prob + (0.0 if r.priority else -1.0)).name
        stage_slot = st.container()
        c_view, c_path = st.columns([1.25, 1] if mobile else [1, 1.15], gap="small")
        view = c_view.segmented_control("Ver", [VIEW_MAP, VIEW_RAW], default=VIEW_MAP, key="view") or VIEW_MAP
        selected = c_path.selectbox("Mapa de", names, index=names.index(default), key=f"path:{key}",
                                    format_func=lambda n: pretty(n) + ("  ★" if n in cfg.priority_classes else ""))
        sel = pred.by_name(selected)
        boxes = []
        if view == VIEW_MAP:
            heat = run_cam(predictor, key, gray, clahe, selected)
            boxes = extract_boxes(heat, cam_thr, cfg.explain.min_area_frac, cfg.explain.max_boxes) if show_boxes else []
            shown, alt = overlay_heatmap(pred.gray, heat, boxes, alpha, label=None), f"Mapa de calor de {selected}"
        else:
            shown, alt = pred.gray, "Radiografía original"
        stage_slot.markdown(stage(shown, alt) + image_note(sel, view, cfg, len(boxes)), unsafe_allow_html=True)

with right:
    if gray is None:
        st.markdown('<div class="tl-card"><div class="tl-empty" style="border:0"><b>Aquí verás el resultado</b>'
                    "Elige un caso de muestra o sube tu radiografía.</div></div>", unsafe_allow_html=True)
    else:
        st.markdown(result_card(pred, selected, details, mobile), unsafe_allow_html=True)

if gray is not None and not predictor.trained:
    st.error("⚠️ MODO DEMO: red sin entrenar. Ningún valor mostrado es clínicamente válido.")
