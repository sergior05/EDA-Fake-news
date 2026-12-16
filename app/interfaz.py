import html as html_lib
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st


# ==========================================================
# 1. CONFIGURACIÓN
# ==========================================================

RUTA_PROYECTO = Path(__file__).resolve().parent.parent

if str(RUTA_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RUTA_PROYECTO))

from src.prediccion import predecir_noticia


st.set_page_config(
    page_title="Detector de noticias",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CLASE_FALSA = "NOTICIA FALSA"
CLASE_VERDADERA = "NOTICIA VERDADERA"
CLASES_VALIDAS = (CLASE_FALSA, CLASE_VERDADERA)

MIN_PALABRAS = 40
VISTAS = ["Analizar", "Sesión", "Sobre el sistema"]

PALABRAS_ESPANOL = {
    "el", "la", "los", "las", "de", "del", "que", "y", "en", "un", "una",
    "por", "con", "para", "se", "es", "su", "al", "lo", "como", "más",
}

EJEMPLOS = {
    "informativo": {
        "titulo": "City council approves budget for new bus lanes after public consultation",
        "contenido": (
            "The city council voted 7 to 2 on Tuesday to approve a municipal budget "
            "that includes funding for dedicated bus lanes on three major avenues. "
            "According to the transport department, construction will begin in the "
            "spring and is expected to take eighteen months. Officials said the plan "
            "followed four public hearings and a review by an independent traffic "
            "study. Residents will be able to submit comments on the project "
            "schedule through the city website until the end of the month."
        ),
    },
    "sensacionalista": {
        "titulo": "SHOCKING: Scientists secretly admit tap water is being replaced with a mind-control formula",
        "contenido": (
            "An anonymous insider has revealed what the media refuses to tell you. "
            "According to sources who cannot be named, a hidden committee has been "
            "adding a secret compound to the water supply of every major city. "
            "Experts are being silenced and the government is desperate to delete "
            "this story before it goes viral. Share this immediately before it is "
            "taken down, because they do not want you to know the truth about what "
            "is in your glass."
        ),
    },
}

# Iconos de línea (estilo Lucide) para las fichas de encabezado
ICONOS = {
    "documento": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/>',
    "resultado": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "grafico": '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "historial": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "escudo": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
}


def icono_svg(nombre: str) -> str:
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f"{ICONOS[nombre]}</svg>"
    )


# ==========================================================
# 2. ESTILOS
# ==========================================================

st.markdown(
    """
<style>

    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        color-scheme: light;
        --ink: #15151F;
        --text: #3A3A48;
        --muted: #7C7C8C;
        --panel: #F5F5F9;
        --line: #E4E4EC;
        --accent: #5B45E0;
        --accent-dark: #4733C7;
        --accent-tint: #ECE9FD;
        --accent-text: #4330C2;
        --fake: #C42B31;
        --fake-tint: #FDECEC;
        --real: #10795A;
        --real-tint: #E6F5EF;
    }

    /* BASE */

    .stApp {
        background: #FFFFFF;
        color: var(--ink);
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        display: none;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        color: var(--ink) !important;
    }

    .stMarkdown p, .stMarkdown li {
        color: var(--text);
    }

    /* BARRA SUPERIOR */

    .brand {
        display: flex;
        align-items: center;
        gap: 11px;
        font-weight: 700;
        font-size: 16px;
        color: var(--ink);
    }

    .brand-logo {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: var(--accent);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .brand-logo svg {
        width: 19px;
        height: 19px;
    }

    .top-chip {
        display: inline-block;
        float: right;
        font-size: 13px;
        font-weight: 600;
        color: var(--accent-text);
        background: var(--accent-tint);
        border-radius: 999px;
        padding: 6px 14px;
    }

    .bar-line {
        height: 1px;
        background: var(--line);
        margin: 10px 0 0 0;
    }

    /* NAVEGACIÓN EN PASTILLAS */

    [data-testid="stSegmentedControl"] {
        justify-content: center;
    }

    [data-testid="stSegmentedControl"] button,
    [data-testid="stSegmentedControl"] label {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        color: var(--ink) !important;
        border-radius: 999px !important;
        padding: 6px 18px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        margin: 0 3px !important;
    }

    [data-testid="stSegmentedControl"] button *,
    [data-testid="stSegmentedControl"] label * {
        color: inherit !important;
    }

    [data-testid="stSegmentedControl"] button[aria-checked="true"],
    [data-testid="stSegmentedControl"] button[aria-pressed="true"],
    [data-testid="stSegmentedControl"] button[data-testid="stBaseButton-segmented_controlActive"] {
        background: var(--accent-tint) !important;
        border-color: var(--accent) !important;
        color: var(--accent-text) !important;
    }

    /* ENCABEZADO PRINCIPAL */

    .hero {
        text-align: center;
        padding: 46px 0 30px 0;
    }

    .hero-title {
        font-size: 58px;
        line-height: 1.05;
        font-weight: 800;
        letter-spacing: -2.4px;
        color: var(--ink);
        max-width: 860px;
        margin: 0 auto 18px auto;
    }

    .hero-title span {
        color: #8B8B9C;
    }

    .hero-sub {
        font-size: 17px;
        line-height: 1.65;
        color: var(--muted);
        max-width: 640px;
        margin: 0 auto;
    }

    /* PANEL GRIS */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 26px;
        padding: 12px 14px;
    }

    .head {
        display: flex;
        align-items: center;
        gap: 13px;
        margin-bottom: 18px;
    }

    .head-tile {
        width: 44px;
        height: 44px;
        border-radius: 13px;
        background: var(--accent-tint);
        color: var(--accent);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }

    .head-tile svg {
        width: 21px;
        height: 21px;
    }

    .head-t {
        font-size: 19px;
        font-weight: 700;
        color: var(--ink);
        line-height: 1.2;
    }

    .head-s {
        font-size: 13.5px;
        color: var(--muted);
        margin-top: 1px;
    }

    /* CAMPOS */

    .stTextInput label p,
    .stTextArea label p,
    .stSelectbox label p,
    .stRadio label p {
        font-size: 14px !important;
        font-weight: 600 !important;
        color: var(--text) !important;
    }

    .stTextInput input,
    .stTextArea textarea {
        background: #FFFFFF !important;
        color: var(--ink) !important;
        border: 1px solid var(--line) !important;
        border-radius: 12px !important;
        font-size: 14.5px !important;
        font-family: inherit !important;
    }

    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder {
        color: #A3A3B3 !important;
    }

    .stTextInput input:focus,
    .stTextArea textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px rgba(91, 69, 224, 0.16) !important;
    }

    [data-baseweb="select"] > div {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        border-radius: 12px !important;
        color: var(--ink) !important;
    }

    [data-baseweb="select"] * {
        color: var(--ink) !important;
    }

    /* BOTONES: chips por defecto, principal en violeta */

    .stButton button,
    .stDownloadButton button {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        border-radius: 999px !important;
        color: var(--ink) !important;
        font-weight: 600 !important;
        font-size: 13.5px !important;
        padding: 0.45rem 1rem !important;
        box-shadow: none !important;
        transition: background 0.15s ease, border-color 0.15s ease;
    }

    .stButton button *,
    .stDownloadButton button * {
        color: var(--ink) !important;
    }

    .stButton button:hover,
    .stDownloadButton button:hover {
        background: var(--accent-tint) !important;
        border-color: var(--accent) !important;
    }

    .stButton button:hover *,
    .stDownloadButton button:hover * {
        color: var(--accent-text) !important;
    }

    .stButton button[kind="primary"],
    .stButton button[data-testid="stBaseButton-primary"] {
        background: var(--accent) !important;
        border: 1px solid var(--accent) !important;
        border-radius: 14px !important;
        padding: 0.75rem 1.2rem !important;
        font-size: 15px !important;
    }

    .stButton button[kind="primary"] *,
    .stButton button[data-testid="stBaseButton-primary"] * {
        color: #FFFFFF !important;
    }

    .stButton button[kind="primary"]:hover,
    .stButton button[data-testid="stBaseButton-primary"]:hover {
        background: var(--accent-dark) !important;
        border-color: var(--accent-dark) !important;
    }

    .stButton button[kind="primary"]:hover *,
    .stButton button[data-testid="stBaseButton-primary"]:hover * {
        color: #FFFFFF !important;
    }

    button:focus-visible,
    input:focus-visible,
    textarea:focus-visible {
        outline: 2px solid var(--accent) !important;
        outline-offset: 2px;
    }

    /* MÉTRICAS */

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        padding: 16px 18px;
        border-radius: 16px;
    }

    [data-testid="stMetricLabel"] p {
        color: var(--muted) !important;
        font-size: 13px !important;
    }

    [data-testid="stMetricValue"] {
        color: var(--ink) !important;
        font-weight: 700;
    }

    /* RESULTADO */

    .verdict {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 24px 26px 22px 26px;
    }

    .verdict-pill {
        display: inline-block;
        font-size: 12.5px;
        font-weight: 700;
        border-radius: 999px;
        padding: 4px 12px;
        margin-bottom: 12px;
    }

    .fake .verdict-pill { background: var(--fake-tint); color: var(--fake); }
    .real .verdict-pill { background: var(--real-tint); color: var(--real); }

    .verdict-title {
        font-size: 40px;
        line-height: 1.1;
        font-weight: 800;
        letter-spacing: -1.4px;
        margin: 0 0 8px 0;
    }

    .fake .verdict-title { color: var(--fake); }
    .real .verdict-title { color: var(--real); }

    .verdict-headline {
        font-size: 13.5px;
        color: var(--muted);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* ESCALA */

    .scale {
        position: relative;
        margin: 46px 4px 8px 4px;
    }

    .scale-track {
        height: 10px;
        border-radius: 999px;
        background: linear-gradient(
            90deg,
            #F6CFCF 0%, #F6CFCF 49.6%,
            #C9C9D6 49.6%, #C9C9D6 50.4%,
            #C4E6D9 50.4%, #C4E6D9 100%
        );
    }

    .scale-marker {
        position: absolute;
        top: -7px;
        left: var(--pos);
        width: 4px;
        height: 24px;
        margin-left: -2px;
        border-radius: 2px;
        animation: mover 0.9s cubic-bezier(0.2, 0.8, 0.2, 1) both;
    }

    .scale-value {
        position: absolute;
        top: -38px;
        left: var(--pos);
        transform: translateX(-50%);
        font-size: 13px;
        font-weight: 700;
        color: #FFFFFF;
        padding: 3px 10px;
        border-radius: 8px;
        white-space: nowrap;
        animation: mover 0.9s cubic-bezier(0.2, 0.8, 0.2, 1) both;
    }

    .fake .scale-marker, .fake .scale-value { background: var(--fake); }
    .real .scale-marker, .real .scale-value { background: var(--real); }

    @keyframes mover {
        from { left: 50%; }
        to   { left: var(--pos); }
    }

    .scale-labels {
        display: flex;
        justify-content: space-between;
        font-size: 12.5px;
        color: var(--muted);
        margin-top: 12px;
    }

    .facts {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin-top: 20px;
        padding-top: 16px;
        border-top: 1px solid var(--line);
    }

    .fact-k {
        font-size: 12.5px;
        color: var(--muted);
        margin-bottom: 2px;
    }

    .fact-v {
        font-size: 18px;
        font-weight: 700;
        color: var(--ink);
    }

    /* ESTADO VACÍO */

    .empty {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 26px;
    }

    .empty-title {
        font-size: 19px;
        font-weight: 700;
        margin-bottom: 8px;
        color: var(--ink);
    }

    .empty p {
        font-size: 14px;
        line-height: 1.65;
        color: var(--text);
        margin: 0 0 10px 0;
    }

    /* DISTRIBUCIÓN */

    .dist {
        display: flex;
        height: 12px;
        border-radius: 999px;
        overflow: hidden;
        background: #E3E3EC;
        margin: 14px 0 10px 0;
    }

    .dist-fake { background: var(--fake); }
    .dist-real { background: var(--real); }

    .dist-legend {
        display: flex;
        gap: 22px;
        font-size: 13px;
        color: var(--text);
    }

    .dot {
        display: inline-block;
        width: 9px;
        height: 9px;
        border-radius: 50%;
        margin-right: 7px;
    }

    .footer {
        margin-top: 40px;
        padding-top: 16px;
        border-top: 1px solid var(--line);
        font-size: 12.5px;
        color: var(--muted);
        text-align: center;
    }

    @media (prefers-reduced-motion: reduce) {
        .scale-marker, .scale-value { animation: none; }
    }

    @media (max-width: 800px) {
        .hero-title { font-size: 38px; letter-spacing: -1.4px; }
        .verdict-title { font-size: 32px; }
        .facts { grid-template-columns: 1fr; }
    }

</style>
""",
    unsafe_allow_html=True,
)


# ==========================================================
# 3. ESTADO DE LA APLICACIÓN
# ==========================================================

st.session_state.setdefault("historial", [])
st.session_state.setdefault("resultado_actual", None)
st.session_state.setdefault("titulo_noticia", "")
st.session_state.setdefault("contenido_noticia", "")
st.session_state.setdefault("contador", 0)
st.session_state.setdefault("vista", "Analizar")


# ==========================================================
# 4. UTILIDADES
# ==========================================================

def md_html(contenido: str) -> None:
    """Renderiza HTML sin que Markdown lo interprete como bloque de código."""
    st.markdown(textwrap.dedent(contenido).strip(), unsafe_allow_html=True)


def encabezado_panel(icono: str, titulo: str, descripcion: str = "") -> None:
    md_html(
        f"""
        <div class="head">
        <div class="head-tile">{icono_svg(icono)}</div>
        <div><div class="head-t">{titulo}</div><div class="head-s">{descripcion}</div></div>
        </div>
        """
    )


def contar_palabras(texto: str) -> int:
    return len(texto.split())


def parece_espanol(texto: str) -> bool:
    palabras = [p.strip(".,;:¡!¿?()\"'").lower() for p in texto.split()]
    if len(palabras) < 15:
        return False
    coincidencias = sum(1 for p in palabras if p in PALABRAS_ESPANOL)
    return coincidencias / len(palabras) > 0.14


def lectura_senal(confianza: float) -> str:
    if confianza >= 85:
        return "Fuerte"
    if confianza >= 65:
        return "Moderada"
    return "Débil"


def etiqueta_clase(clasificacion: str) -> str:
    return "Verdadera" if clasificacion == CLASE_VERDADERA else "Falsa"


# ==========================================================
# 5. CALLBACKS
# ==========================================================

def cargar_ejemplo(clave: str) -> None:
    ejemplo = EJEMPLOS[clave]
    st.session_state.titulo_noticia = ejemplo["titulo"]
    st.session_state.contenido_noticia = ejemplo["contenido"]
    st.session_state.resultado_actual = None


def limpiar_campos() -> None:
    st.session_state.titulo_noticia = ""
    st.session_state.contenido_noticia = ""
    st.session_state.resultado_actual = None


def limpiar_historial() -> None:
    st.session_state.historial = []
    st.session_state.resultado_actual = None
    st.session_state.contador = 0


def cargar_registro() -> None:
    id_seleccionado = st.session_state.get("sel_registro")
    for registro in st.session_state.historial:
        if registro["id"] == id_seleccionado:
            st.session_state.titulo_noticia = registro["titulo"]
            st.session_state.contenido_noticia = registro["contenido"]
            st.session_state.resultado_actual = registro
            st.session_state.vista = "Analizar"
            break


# ==========================================================
# 6. ANÁLISIS
# ==========================================================

def ejecutar_analisis(titulo: str, contenido: str) -> None:

    if not titulo.strip() or not contenido.strip():
        st.warning("Completa el título y el contenido para continuar.")
        return

    try:
        inicio = time.perf_counter()

        with st.spinner("El modelo LSTM está leyendo la noticia..."):
            resultado = predecir_noticia(titulo, contenido)

        duracion = time.perf_counter() - inicio

    except FileNotFoundError:
        st.error(
            "No se encontraron el modelo o el tokenizador. "
            "Verifica los archivos de la carpeta models."
        )
        return

    except Exception as error:
        st.error("Ocurrió un error durante el análisis.")
        st.caption(f"Detalle técnico: {error}")
        return

    if resultado is None:
        st.warning("No fue posible generar una clasificación.")
        return

    clasificacion, confianza = resultado

    if clasificacion not in CLASES_VALIDAS:
        st.error("La clasificación recibida no es válida.")
        return

    st.session_state.contador += 1

    registro = {
        "id": st.session_state.contador,
        "titulo": titulo.strip(),
        "contenido": contenido.strip(),
        "clasificacion": clasificacion,
        "confianza": float(confianza),
        "palabras": contar_palabras(contenido),
        "espanol": parece_espanol(titulo + " " + contenido),
        "duracion": duracion,
        "fecha": datetime.now().strftime("%d/%m/%Y %H:%M"),
    }

    st.session_state.historial.insert(0, registro)
    st.session_state.resultado_actual = registro

    st.toast("Análisis completado", icon="✅")


# ==========================================================
# 7. COMPONENTES DE RESULTADO
# ==========================================================

def mostrar_resultado(registro: dict) -> None:

    es_real = registro["clasificacion"] == CLASE_VERDADERA
    confianza = max(0.0, min(100.0, registro["confianza"]))

    clase_css = "real" if es_real else "fake"
    veredicto = "Noticia verdadera" if es_real else "Noticia falsa"

    # La escala va de falsa (izquierda) a verdadera (derecha).
    posicion = 50 + confianza / 2 if es_real else 50 - confianza / 2

    titular = html_lib.escape(registro["titulo"])

    md_html(
        f"""
        <div class="verdict {clase_css}">
        <div class="verdict-pill">Clasificación del modelo</div>
        <div class="verdict-title">{veredicto}</div>
        <div class="verdict-headline" title="{titular}">{titular}</div>
        <div class="scale" style="--pos: {posicion:.1f}%;">
        <div class="scale-value">{confianza:.1f}%</div>
        <div class="scale-track"></div>
        <div class="scale-marker"></div>
        <div class="scale-labels"><span>Falsa</span><span>Indeterminada</span><span>Verdadera</span></div>
        </div>
        <div class="facts">
        <div><div class="fact-k">Puntuación</div><div class="fact-v">{confianza:.2f}%</div></div>
        <div><div class="fact-k">Señal del modelo</div><div class="fact-v">{lectura_senal(confianza)}</div></div>
        <div><div class="fact-k">Tiempo de análisis</div><div class="fact-v">{registro["duracion"]:.2f} s</div></div>
        </div>
        </div>
        """
    )

    st.write("")

    if registro.get("espanol"):
        st.warning(
            "El texto parece estar en español. El modelo se entrenó "
            "principalmente con noticias en inglés, así que este resultado "
            "puede ser poco fiable."
        )

    if registro["palabras"] < MIN_PALABRAS:
        st.info(
            f"El texto tiene {registro['palabras']} palabras. Con menos de "
            f"{MIN_PALABRAS} el modelo dispone de poco contexto."
        )

    st.caption(
        "La puntuación es la estimación del modelo para la clase asignada. "
        "No es una probabilidad calibrada ni una verificación de los hechos."
    )


def mostrar_estado_vacio() -> None:
    md_html(
        """
        <div class="empty">
        <div class="empty-title">El resultado aparecerá aquí</div>
        <p>Escribe o pega una noticia y pulsa <b>Analizar noticia</b>. Si solo quieres probar la herramienta, carga uno de los ejemplos.</p>
        <p><b>Cómo leer la escala.</b> La marca se desplaza hacia la izquierda si el modelo la considera falsa y hacia la derecha si la considera verdadera. Cuanto más lejos del centro, más fuerte es su señal.</p>
        <p><b>Importante.</b> El modelo reconoce patrones de redacción. No consulta fuentes ni comprueba hechos.</p>
        </div>
        """
    )


# ==========================================================
# 8. VISTAS
# ==========================================================

def vista_analizar() -> None:

    md_html(
        """
        <div class="hero">
        <div class="hero-title">Pega la noticia, <span>el modelo la clasifica.</span></div>
        <div class="hero-sub">Una red neuronal LSTM lee el título y el contenido y los clasifica como noticia verdadera o falsa. El resultado es orientativo: reconoce patrones de redacción, no verifica hechos.</div>
        </div>
        """
    )

    with st.container(border=True):

        col_form, col_resultado = st.columns([1.1, 1], gap="large")

        with col_form:

            encabezado_panel(
                "documento",
                "Noticia",
                "Escribe o pega el texto completo, o prueba un ejemplo.",
            )

            c1, c2, c3 = st.columns(3)

            c1.button(
                "Ejemplo informativo",
                on_click=cargar_ejemplo,
                args=("informativo",),
                use_container_width=True,
            )
            c2.button(
                "Ejemplo sensacionalista",
                on_click=cargar_ejemplo,
                args=("sensacionalista",),
                use_container_width=True,
            )
            c3.button(
                "Borrar campos",
                on_click=limpiar_campos,
                use_container_width=True,
            )

            titulo = st.text_input(
                "Título",
                placeholder="Título de la noticia",
                key="titulo_noticia",
            )

            contenido = st.text_area(
                "Contenido",
                placeholder="Pega aquí el texto completo de la noticia...",
                height=260,
                key="contenido_noticia",
            )

            palabras = contar_palabras(contenido)
            st.caption(f"{palabras} palabras, {len(contenido)} caracteres")

            if 0 < palabras < MIN_PALABRAS:
                st.caption(
                    f"Con menos de {MIN_PALABRAS} palabras el resultado "
                    "puede ser menos fiable."
                )

            analizar = st.button(
                "Analizar noticia",
                type="primary",
                use_container_width=True,
            )

            if analizar:
                ejecutar_analisis(titulo, contenido)

        with col_resultado:

            encabezado_panel(
                "resultado",
                "Resultado",
                "Clasificación y fuerza de la señal del modelo.",
            )

            actual = st.session_state.resultado_actual

            if actual is None:
                mostrar_estado_vacio()
            else:
                mostrar_resultado(actual)


def vista_sesion() -> None:

    historial = st.session_state.historial
    total = len(historial)

    falsas = sum(1 for r in historial if r["clasificacion"] == CLASE_FALSA)
    verdaderas = total - falsas
    promedio = (
        sum(r["confianza"] for r in historial) / total if total else 0.0
    )

    with st.container(border=True):

        encabezado_panel(
            "grafico",
            "Resumen de la sesión",
            "Clasificaciones realizadas desde que abriste la aplicación.",
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Análisis realizados", total)
        c2.metric("Clasificadas como falsas", falsas)
        c3.metric("Clasificadas como verdaderas", verdaderas)
        c4.metric("Puntuación media", f"{promedio:.1f}%" if total else "—")

        if total:
            pct_falsas = falsas / total * 100
            pct_verdaderas = 100 - pct_falsas

            md_html(
                f"""
                <div class="dist">
                <div class="dist-fake" style="width: {pct_falsas:.1f}%;"></div>
                <div class="dist-real" style="width: {pct_verdaderas:.1f}%;"></div>
                </div>
                <div class="dist-legend">
                <span><span class="dot" style="background:#C42B31;"></span>Falsas {pct_falsas:.0f}%</span>
                <span><span class="dot" style="background:#10795A;"></span>Verdaderas {pct_verdaderas:.0f}%</span>
                </div>
                """
            )

    st.write("")

    with st.container(border=True):

        encabezado_panel(
            "historial",
            "Historial",
            "Filtra, ordena, exporta o vuelve a abrir cualquier análisis.",
        )

        if not historial:
            st.info(
                "Todavía no hay análisis. Ve a la vista Analizar, clasifica "
                "una noticia y el resultado se guardará aquí."
            )
            return

        f1, f2 = st.columns([1, 1.4])

        with f1:
            filtro = st.radio(
                "Mostrar",
                ["Todas", "Falsas", "Verdaderas"],
                horizontal=True,
            )

        with f2:
            busqueda = st.text_input(
                "Buscar en los títulos",
                placeholder="Escribe una palabra del título",
            )

        filtrados = historial

        if filtro == "Falsas":
            filtrados = [r for r in filtrados if r["clasificacion"] == CLASE_FALSA]
        elif filtro == "Verdaderas":
            filtrados = [r for r in filtrados if r["clasificacion"] == CLASE_VERDADERA]

        if busqueda.strip():
            termino = busqueda.strip().lower()
            filtrados = [r for r in filtrados if termino in r["titulo"].lower()]

        if not filtrados:
            st.info("Ningún análisis coincide con los filtros actuales.")
            return

        tabla = pd.DataFrame(
            [
                {
                    "Fecha": r["fecha"],
                    "Título": r["titulo"],
                    "Clasificación": etiqueta_clase(r["clasificacion"]),
                    "Puntuación": r["confianza"],
                    "Palabras": r["palabras"],
                }
                for r in filtrados
            ]
        )

        st.dataframe(
            tabla,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Puntuación": st.column_config.ProgressColumn(
                    "Puntuación",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
            },
        )

        a1, a2 = st.columns([1.6, 1])

        with a1:
            por_id = {r["id"]: r for r in filtrados}

            st.selectbox(
                "Abrir un análisis anterior",
                options=list(por_id.keys()),
                format_func=lambda i: f"{por_id[i]['fecha']} - {por_id[i]['titulo'][:70]}",
                key="sel_registro",
            )

            st.button(
                "Abrir en el analizador",
                on_click=cargar_registro,
                use_container_width=True,
            )

        with a2:
            st.write("")
            st.download_button(
                "Descargar historial (CSV)",
                data=tabla.to_csv(index=False).encode("utf-8-sig"),
                file_name="historial_analisis.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.button(
                "Vaciar historial",
                on_click=limpiar_historial,
                use_container_width=True,
            )


def vista_sistema() -> None:

    with st.container(border=True):

        encabezado_panel(
            "info",
            "Sobre el sistema",
            "Qué hace esta herramienta y dónde están sus límites.",
        )

        c1, c2 = st.columns(2, gap="large")

        with c1:
            st.markdown("**Cómo funciona**")
            st.write(
                "El texto se convierte en una secuencia numérica con el "
                "tokenizador y pasa por una red neuronal LSTM entrenada para "
                "separar noticias falsas de verdaderas. El modelo devuelve la "
                "clase asignada y una puntuación."
            )
            st.write(
                "Es un proyecto académico desarrollado con Python, "
                "TensorFlow / Keras y Streamlit."
            )

        with c2:
            st.markdown("**Cómo interpretar el resultado**")
            st.write(
                "La puntuación indica cuánta señal encontró el modelo para la "
                "clase asignada. No es una probabilidad calibrada. Úsala como "
                "una pista, no como una conclusión."
            )

        st.write("")

        st.warning(
            "El sistema no consulta fuentes externas ni verifica los hechos "
            "descritos. Los resultados son orientativos y no confirman que "
            "una noticia sea verdadera o falsa."
        )

        st.info(
            "El modelo se entrenó principalmente con noticias en inglés. Con "
            "textos en español sus resultados pueden ser poco fiables."
        )


# ==========================================================
# 9. BARRA SUPERIOR
# ==========================================================

def barra_superior() -> None:

    total = len(st.session_state.historial)

    try:
        izquierda, centro, derecha = st.columns(
            [1.3, 2, 1.3], vertical_alignment="center"
        )
    except TypeError:
        izquierda, centro, derecha = st.columns([1.3, 2, 1.3])

    with izquierda:
        md_html(
            f"""
            <div class="brand"><div class="brand-logo">{icono_svg("escudo")}</div>Detector de noticias</div>
            """
        )

    with centro:
        if hasattr(st, "segmented_control"):
            st.segmented_control(
                "Vista",
                VISTAS,
                key="vista",
                label_visibility="collapsed",
            )
        else:
            st.radio(
                "Vista",
                VISTAS,
                key="vista",
                horizontal=True,
                label_visibility="collapsed",
            )

    with derecha:
        texto = f"{total} análisis en esta sesión" if total else "Modelo LSTM"
        md_html(f'<span class="top-chip">{texto}</span>')

    md_html('<div class="bar-line"></div>')


# ==========================================================
# 10. PÁGINA PRINCIPAL
# ==========================================================

barra_superior()

vista_activa = st.session_state.get("vista") or "Analizar"

if vista_activa == "Analizar":
    vista_analizar()
elif vista_activa == "Sesión":
    st.write("")
    vista_sesion()
else:
    st.write("")
    vista_sistema()

md_html(
    """
    <div class="footer">Sistema académico de clasificación automática de noticias. Desarrollado con Python, TensorFlow / Keras y Streamlit.</div>
    """
)