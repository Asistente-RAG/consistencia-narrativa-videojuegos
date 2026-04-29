# indexar_lore.py — Carga e indexa todos los documentos de lore en ChromaDB
# Corre este script UNA vez (o cada vez que actualices los docs)

import os
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path

# ─── CONFIGURACIÓN ──────────────────────────────────────────────────────────
LORE_DIR = "./lore-aldric"          # carpeta con tus docs .md
DB_DIR   = "./chroma_db"     # donde se guarda la base vectorial (persistente)
MODELO   = "all-MiniLM-L6-v2"
COLECCION = "reino_aldric"

# ─── 1. CARGAR MODELO DE EMBEDDINGS ─────────────────────────────────────────
print("[1/4] Cargando modelo de embeddings...")
model = SentenceTransformer(MODELO)
print(f"  ✓ Modelo '{MODELO}' listo")

# ─── 2. LEER TODOS LOS .md RECURSIVAMENTE ───────────────────────────────────
print("[2/4] Leyendo documentos de lore...")
documentos = []
metadatos  = []
ids        = []

for path in sorted(Path(LORE_DIR).rglob("*.md")):
    texto = path.read_text(encoding="utf-8").strip()
    if not texto:
        continue
    categoria = path.parent.name          # personajes, regiones, etc.
    nombre    = path.stem                 # rey_aldric, aldracor_capital, etc.
    doc_id    = f"{categoria}/{nombre}"

    documentos.append(texto)
    metadatos.append({"categoria": categoria, "archivo": nombre, "ruta": str(path)})
    ids.append(doc_id)
    print(f"  • {doc_id}")

print(f"\n  ✓ {len(documentos)} documentos cargados")

# ─── 3. CONECTAR / CREAR CHROMADB PERSISTENTE ───────────────────────────────
print("\n[3/4] Inicializando ChromaDB...")
client = chromadb.PersistentClient(path=DB_DIR)

# Si la colección ya existe la borramos para re-indexar limpio
try:
    client.delete_collection(COLECCION)
    print(f"  ℹ Colección anterior eliminada")
except:
    pass

collection = client.create_collection(
    name=COLECCION,
    metadata={"hnsw:space": "cosine"}   # similitud coseno para texto
)
print(f"  ✓ Colección '{COLECCION}' creada")

# ─── 4. GENERAR EMBEDDINGS E INDEXAR ────────────────────────────────────────
print("\n[4/4] Generando embeddings e indexando...")
embeddings = model.encode(documentos, show_progress_bar=True)

collection.add(
    documents=documentos,
    embeddings=embeddings.tolist(),
    metadatas=metadatos,
    ids=ids
)

print(f"\n✅ Indexación completa.")
print(f"   {len(documentos)} documentos indexados en '{DB_DIR}'")
print(f"   Colección: '{COLECCION}'")
print(f"\nAhora puedes correr: streamlit run chatbot.py")
