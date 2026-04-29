# chatbot_lore.py — Asistente de consistencia narrativa · Sistema RAG
# streamlit run chatbot_lore.py

import streamlit as st
import chromadb
import requests
import json
import subprocess
from sentence_transformers import SentenceTransformer
from pathlib import Path

# ─── CONFIG ──────────────────────────────────────────────────────────────────
DB_DIR      = "./chroma_db"
LORE_DIR    = "./lore"
CONFIG_FILE = "./config.json"
COLECCION   = "lore_activo"
MODELO      = "all-MiniLM-L6-v2"
LLM_MODEL   = "llama3.2"
OLLAMA_URL  = "http://localhost:11434/api/generate"
N_RESULTS   = 6

SUBCARPETAS = ["personajes", "regiones", "historia", "facciones", "mecanicas", "artefactos"]

# ─── PROMPT GENÉRICO ─────────────────────────────────────────────────────────
PROMPT = """Eres un editor narrativo. Tienes acceso a los siguientes documentos de lore:
 
{contexto}
 
Un diseñador te hace esta consulta sobre el lore: {pregunta}
 
Busca en los documentos de arriba si hay inconsistencias, contradicciones o huecos relacionados con esa consulta. Responde SOLO con este formato:

**Tipo detectado:**
[CONSISTENCIA / HUECO ARGUMENTAL / CRONOLOGÍA / MECÁNICA VS LORE / CONSULTA GENERAL]

**Veredicto:**
[✅ Sin problemas / ⚠ Posible conflicto / ❌ Contradicción clara / 🕳 Hueco argumental]

**Análisis:**
[tu análisis aquí]

**Fuentes usadas:**
[documentos usados]

**Recomendación:**
[qué hacer]"""

# ─── CONFIG PERSISTENTE ───────────────────────────────────────────────────────
def guardar_nombre(nombre: str):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump({"nombre": nombre}, f)

def cargar_nombre() -> str:
    try:
        return json.loads(Path(CONFIG_FILE).read_text(encoding="utf-8")).get("nombre", "")
    except Exception:
        return ""

# ─── RECURSOS ─────────────────────────────────────────────────────────────────
@st.cache_resource
def cargar_modelo():
    return SentenceTransformer(MODELO)

def get_collection():
    return chromadb.PersistentClient(path=DB_DIR).get_collection(COLECCION)

def reindexar() -> tuple[int, list[str]]:
    model  = cargar_modelo()
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLECCION)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLECCION,
        metadata={"hnsw:space": "cosine"}
    )
    documentos, metadatos, ids, advertencias = [], [], [], []

    for path in sorted(Path(LORE_DIR).rglob("*.md")):
        try:
            texto = path.read_text(encoding="utf-8").strip()
        except Exception:
            advertencias.append(f"No se pudo leer: {path.name}")
            continue
        if not texto:
            continue
        cat    = path.parent.name
        nombre = path.stem
        doc_id = f"{cat}/{nombre}"
        documentos.append(texto)
        metadatos.append({"categoria": cat, "archivo": nombre})
        ids.append(doc_id)

    if not documentos:
        return 0, ["No se encontraron archivos .md en ./lore"]

    collection.add(
        documents=documentos,
        embeddings=cargar_modelo().encode(documentos).tolist(),
        metadatas=metadatos,
        ids=ids
    )
    return len(documentos), advertencias

def recuperar_contexto(pregunta, collection, model):
    res = collection.query(
        query_embeddings=model.encode([pregunta]).tolist(),
        n_results=N_RESULTS,
        include=["documents", "metadatas", "distances"]
    )
    return res["documents"][0], res["metadatas"][0], res["distances"][0]

def limpiar_respuesta(texto: str) -> str:
    """
    Garantiza que la respuesta tenga el formato correcto
    independientemente de lo que Llama haya generado.
    """
    import re

    # Si el LLM devolvió basura o texto sin estructura, lo detectamos
    tiene_tipo     = "**Tipo detectado:**" in texto or "Tipo detectado:" in texto
    tiene_veredicto = any(e in texto for e in ["✅", "⚠", "❌", "🕳", "🔍"])

    # Si no tiene ni tipo ni veredicto, es respuesta en formato libre
    # Intentamos extraer el veredicto por palabras clave
    if not tiene_veredicto:
        t = texto.lower()
        if any(w in t for w in ["contradicción", "contradiccion", "se contradicen", "incoherente"]):
            veredicto = "❌ Contradicción clara"
        elif any(w in t for w in ["hueco", "no está documentado", "no aparece", "falta información", "no se menciona", "no hay información"]):
            veredicto = "🕳 Hueco argumental"
        elif any(w in t for w in ["coherente", "consistente", "sin problemas", "bien construido", "no hay conflicto", "coinciden"]):
            veredicto = "✅ Sin problemas"
        elif any(w in t for w in ["posible", "tensión", "tension", "ambigüedad", "podría"]):
            veredicto = "⚠ Posible conflicto"
        else:
            veredicto = "⚠ Posible conflicto"

        # Si tampoco tiene tipo detectado, reconstruimos el encabezado
        if not tiene_tipo:
            texto = f"**Tipo detectado:** CONSULTA GENERAL\n**Veredicto:** {veredicto}\n**Análisis:** {texto}\n**Fuentes usadas:** Ver documentos consultados.\n**Recomendación:** Revisa el análisis anterior."

    # Si tiene contenido pero le falta el prefijo **Tipo detectado:**
    elif not tiene_tipo:
        texto = "**Tipo detectado:** CONSULTA GENERAL\n" + texto

    return texto.strip()


def generar_respuesta(pregunta, docs, nombre_proyecto):
    prompt = PROMPT.format(
        proyecto=nombre_proyecto or "este proyecto",
        contexto="\n\n---\n\n".join(docs),
        pregunta=pregunta
    )
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": LLM_MODEL, "prompt": prompt, "stream": False},
            timeout=180
        )
        r.raise_for_status()
        respuesta = r.json()["response"].strip()
        return limpiar_respuesta(respuesta)
    except requests.exceptions.ConnectionError:
        return "⚠ Ollama no está corriendo. Ábrelo e intenta de nuevo."
    except Exception as e:
        return f"⚠ Error: {str(e)}"

def badge(texto):
    # Detección por emoji — lo que el LLM debería poner siempre
    if "❌" in texto: return "error"
    if "🕳" in texto: return "warning"
    if "⚠"  in texto: return "warning"
    if "✅" in texto: return "success"
    # Fallback: si Llama no puso emojis, analiza palabras clave
    t = texto.lower()
    if any(w in t for w in ["contradicción", "contradiccion", "conflicto", "inconsistencia", "incoherente"]):
        return "error"
    if any(w in t for w in ["hueco", "no está documentado", "no aparece", "no se especifica", "falta información"]):
        return "warning"
    if any(w in t for w in ["coherente", "consistente", "sin problemas", "correcto", "bien construido"]):
        return "success"
    # Si hay respuesta larga es porque el LLM respondió algo — mostrar como info
    return "info"

def mostrar_respuesta(respuesta):
    estado = badge(respuesta)
    if estado == "error":     st.error(respuesta)
    elif estado == "warning": st.warning(respuesta)
    elif estado == "success": st.success(respuesta)
    else:                     st.write(respuesta)

# ─── UI ───────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Asistente de Consistencia Narrativa",
    page_icon="📖",
    layout="wide"
)

model          = cargar_modelo()
nombre_guardado = cargar_nombre()

st.title("📖 Asistente de Consistencia Narrativa")
st.caption("Sistema RAG · Detecta inconsistencias en cualquier lore o historia · Llama 3.2")

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:

    # Nombre del proyecto
    st.header("⚙ Proyecto")
    nombre_input = st.text_input(
        "Nombre del proyecto",
        value=nombre_guardado,
        placeholder="Ej: Reino de Aldric, Mi novela..."
    )
    if nombre_input != nombre_guardado:
        guardar_nombre(nombre_input)
        nombre_guardado = nombre_input

    st.divider()

    # Explorador de docs
    st.header("📂 Documentos en ./lore")
    docs_disponibles = sorted(Path(LORE_DIR).rglob("*.md"))

    if docs_disponibles:
        categorias = {}
        for d in docs_disponibles:
            categorias.setdefault(d.parent.name, []).append(d)
        for cat, archivos in sorted(categorias.items()):
            with st.expander(f"📁 {cat}  ({len(archivos)})"):
                for a in archivos:
                    c1, c2 = st.columns([4, 1])
                    c1.caption(a.stem.replace("_", " "))
                    if c2.button("✏", key=f"e_{a}", help="Abrir en VS Code"):
                        subprocess.Popen(["code", str(a.resolve())])
    else:
        st.info("Agrega archivos .md en las subcarpetas de `./lore` y luego reindexar.")

    st.divider()

    # Reindexar
    st.header("🔄 Actualizar sistema")
    st.caption("Después de agregar, editar o eliminar archivos en `./lore`, pulsa este botón.")

    if st.button("⚡ Reindexar corpus", use_container_width=True, type="primary"):
        with st.spinner("Reindexando..."):
            try:
                n, warns = reindexar()
                if n > 0:
                    st.success(f"✓ {n} documentos indexados")
                    st.cache_resource.clear()
                    if "resultado_auditoria" in st.session_state:
                        del st.session_state["resultado_auditoria"]
                else:
                    st.error("No se encontraron documentos.")
                for w in warns:
                    st.warning(w)
            except Exception as e:
                st.error(f"Error: {e}")

    try:
        st.metric("Documentos en BD", get_collection().count())
    except Exception:
        st.caption("⚠ Base de datos no disponible — reindexar primero")

    st.divider()

    # Ejemplos genéricos
    st.header("💡 Ejemplos")
    ejemplos = [
        "¿Cuántos candados rúnicos ha descifrado Marek y cuántos faltan?",
        "¿Es coherente que la Orden espere al Marcado pero Seraphel desconfíe del protagonista?",
        "¿Qué pasó con los seis magos del Consejo tras el sacrificio de Aldric I?",
        "¿Hay algún testigo de la desaparición de Marek del Gremio?",
        "¿La limitación de honestidad de la Magia de Llama contradice el rol de espía de Lirien?",
        "¿Cuánto tiempo pasó entre la caída de Karath y la fundación del Gremio?",
    ]
    for ej in ejemplos:
        if st.button(ej, use_container_width=True, key=f"ej_{ej}"):
            st.session_state["input_externo"] = ej

    st.divider()
    if st.button("🗑 Limpiar chat", use_container_width=True):
        st.session_state["historial"] = []

# ── CHAT ──────────────────────────────────────────────────────────────────────
if "historial" not in st.session_state:
    st.session_state["historial"] = []

contenedor = st.container(height=520)

pregunta = st.chat_input(
    f"Consulta sobre el lore de '{nombre_guardado}'..." if nombre_guardado
    else "Consulta sobre el lore..."
)

if "input_externo" in st.session_state and st.session_state["input_externo"]:
    pregunta = st.session_state["input_externo"]
    st.session_state["input_externo"] = ""

if pregunta:
    with st.spinner("Analizando el lore..."):
        try:
            collection         = get_collection()
            docs, metas, dists = recuperar_contexto(pregunta, collection, model)
            respuesta          = generar_respuesta(pregunta, docs, nombre_guardado)
        except Exception as e:
            respuesta          = f"❌ Error: {e}. ¿Ejecutaste el reindexado primero?"
            docs, metas, dists = [], [], []

    st.session_state["historial"].append({
        "pregunta": pregunta, "respuesta": respuesta,
        "docs": docs, "metas": metas, "dists": dists,
    })

with contenedor:
    for entrada in st.session_state["historial"]:
        with st.chat_message("user"):
            st.write(entrada["pregunta"])
        with st.chat_message("assistant", avatar="📖"):
            mostrar_respuesta(entrada["respuesta"])
            with st.expander("📄 Documentos consultados"):
                for doc, meta, dist in zip(entrada["docs"], entrada["metas"], entrada["dists"]):
                    sim = round((1 - dist) * 100, 1)
                    st.markdown(f"`{meta['categoria']}/{meta['archivo']}` — **{sim}% similitud**")
                    st.text(doc[:300] + "..." if len(doc) > 300 else doc)
                    st.divider()