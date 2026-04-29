# 📖 Asistente de Consistencia Narrativa

Sistema RAG (Retrieval-Augmented Generation) para detectar 
inconsistencias, huecos argumentales y contradicciones en 
documentos de lore de videojuegos o proyectos creativos.

Construido con Python, Streamlit, ChromaDB, Sentence-Transformers 
y Llama 3.2 vía Ollama.

---

## ¿Qué hace?

- Detecta automáticamente el tipo de consulta (consistencia, 
  hueco argumental, cronología, mecánica vs lore)
- Responde con veredicto visual (✅ ⚠ ❌ 🕳)
- Cita los documentos exactos que usó para responder
- Aprende cambios del corpus en tiempo real con el botón Reindexar

---

## Requisitos previos

- Python 3.11
- NVIDIA GPU con CUDA 12.x (recomendado) o CPU
- [Ollama](https://ollama.com) instalado con Llama 3.2

---

## Instalación

### 1. Clona el repositorio
```bash
git clone https://github.com/tuusuario/rag-rpg.git
cd rag-rpg
```

### 2. Crea y activa el entorno virtual
```bash
python -m venv rag-env

# Windows
rag-env\Scripts\activate

# Mac/Linux
source rag-env/bin/activate
```

### 3. Instala PyTorch con CUDA
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```
> Si no tienes GPU, instala la versión CPU:
> `pip install torch`

### 4. Instala las dependencias
```bash
pip install sentence-transformers chromadb streamlit
```

### 5. Descarga el modelo LLM
```bash
ollama pull llama3.2
```

### 6. Indexa el corpus de ejemplo
```bash
python indexar_lore.py
```

### 7. Lanza la aplicación
```bash
streamlit run chatbot_lore.py
```

Abre tu navegador en `http://localhost:8501`

---

## Estructura del proyecto

rag-rpg/
├── lore/                    # Corpus de documentos
│   ├── personajes/          # Un .md por personaje
│   ├── regiones/            # Un .md por región
│   ├── historia/            # Timeline y eventos
│   ├── facciones/           # Grupos y organizaciones
│   ├── mecanicas/           # Reglas del mundo
│   └── artefactos/          # Objetos únicos
├── chatbot_lore.py          # Aplicación principal
├── indexar_lore.py          # Script de indexación
└── README.md

---

## Cómo usar tu propio lore

1. Borra o reemplaza los archivos `.md` en las subcarpetas de `lore/`
2. Crea tus propios documentos — un archivo por entidad
3. Escribe el nombre de tu proyecto en el sidebar de la app
4. Pulsa **⚡ Reindexar corpus**
5. Empieza a consultar

---

## Corpus de ejemplo

El repositorio incluye el lore del **Reino de Aldric**, un mundo 
de fantasía oscura y mitológica creado como caso de prueba. 
Incluye 21 documentos sobre personajes, regiones, historia, 
facciones, mecánicas y artefactos.

---

## Stack tecnológico

| Componente | Tecnología |
|---|---|
| Interfaz | Streamlit |
| Embeddings | Sentence-Transformers (all-MiniLM-L6-v2) |
| Base vectorial | ChromaDB |
| LLM | Llama 3.2 (3B) vía Ollama |
| GPU | PyTorch + CUDA 12.x |

---

## Limitaciones conocidas

- Llama 3.2 de 3B no siempre respeta el formato estructurado
- Solo detecta inconsistencias en información documentada
- El historial no persiste entre sesiones
- Requiere Ollama corriendo en background

---

## Trabajo futuro

- Migrar a Mistral 7B para mejores respuestas
- Implementar HyDE para mejorar retrieval con preguntas vagas
- Añadir evaluación automática con ground truth

---

## Autor

Carolina Perea - Daniel Tobar 
Universidad de Nariño · 2026