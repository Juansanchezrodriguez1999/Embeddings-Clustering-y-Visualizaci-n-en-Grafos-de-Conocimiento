# VisualKnow: Embeddings, Clustering y Visualización en Grafos de Conocimiento

Este proyecto permite procesar archivos RDF/OWL para extraer jerarquías de clases, generar embeddings semánticos utilizando modelos de SentenceTransformers, y visualizar los resultados mediante clustering y análisis interactivo 3D.

Incluye dos componentes principales:

1. `ontology_embedder.py`  
   *Interfaz Gradio para procesar ontologías RDF/OWL y generar archivos de embeddings (.tsv).*

2. `visualizador_streamlit.py`  
   *Aplicación Streamlit para analizar y visualizar interactivamente los embeddings generados.*

---

## Crear entorno virtual

```bash
python -m venv venv
```

## Activar entorno virtual
*Linux / MacOS:*

```bash
source venv/bin/activate
```

*Windows:*

```bash
venv\Scripts\activate
```

## 🔧 Requisitos

Instala los requisitos con:

```bash
pip install -r requirements.txt
```

**Contenido de `requirements.txt`:**

```
gradio
rdflib
torch
sentence-transformers
threadpoolctl
streamlit
pandas
numpy
scikit-learn
plotly
joblib
```

---
## Ejecución

### 1. Procesamiento de RDF/OWL y generación de embeddings

```bash
python ontology_embedder.py
```

Esto abrirá una interfaz Gradio donde puedes subir uno o más archivos `.rdf`, `.owl`, `.xrdf`. El sistema generará dos archivos `.tsv`:

- `metadata.tsv`: contiene las etiquetas jerárquicas de las clases RDF/OWL.
- `embeddings.tsv`: contiene los vectores semánticos generados usando SentenceTransformers.

---

### 2. Visualización interactiva

```bash
streamlit run visualizador_streamlit.py
```

Esto abrirá una interfaz web (localhost). Sube los archivos `metadata.tsv` y `embeddings.tsv` generados en el paso anterior. El sistema:

- Realiza reducción de dimensionalidad (PCA a 3D).
- Ejecuta clustering automático (KMeans optimizando el número de clusters mediante Silhouette Score).
- Visualiza los resultados en 3D con colores diferenciados por cluster.
- Permite seleccionar y mapear nombres de clases duplicadas o comunes entre archivos.

---
## Nota Importante sobre archivos grandes en Streamlit

Por defecto, Streamlit tiene un límite de carga de 100 MB. Para incrementarlo (ej. a 8 GB):

1. Edita o crea el archivo de configuración:

```bash
nano ~/.streamlit/config.toml
```

2. Agrega:

```toml
[server]
maxUploadSize = 8192
```

3. Guarda y reinicia Streamlit.

---
## Estructura del proyecto recomendada

```
.
├── ontology_embedder.py          # Interfaz para generar embeddings
├── visualizador_streamlit.py     # Visualizador Streamlit interactivo
├── requirements.txt              # Dependencias del proyecto
└── README.md                     # Instrucciones
```

---
## Autor

Juan Sánchez Rodríguez — 2025
