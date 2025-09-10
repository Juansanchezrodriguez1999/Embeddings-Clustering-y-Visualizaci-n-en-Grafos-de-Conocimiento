"""
ontology_embedder.py

Este script permite procesar archivos OWL/RDF para extraer jerarquías de clases
y generar embeddings semánticos utilizando SentenceTransformers. La interfaz
está construida con Gradio.

Autor: [Tu nombre]
"""

import os
import gc
import tempfile
import logging
import time

import gradio as gr
import rdflib
import pandas as pd  # No se usa, puedes eliminarlo si deseas
import numpy as np    # No se usa, puedes eliminarlo si deseas
import torch
from rdflib import Graph, BNode, URIRef
from rdflib.namespace import RDF, OWL, RDFS
from rdflib.util import guess_format
from sentence_transformers import SentenceTransformer
import threadpoolctl

# Limitar hilos de BLAS para evitar sobrecarga de CPU
os.environ["OMP_NUM_THREADS"] = "120"
os.environ["MKL_NUM_THREADS"] = "120"
os.environ["OPENBLAS_NUM_THREADS"] = "120"

# Mostrar límites actuales de threads para diagnóstico
print(threadpoolctl.threadpool_limits())

# Configuración del logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Selección de dispositivo (GPU o CPU)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SentenceTransformer('all-MiniLM-L6-v2', device=device)


def get_all_paths(graph: Graph, node: URIRef, visited=None) -> list[list[URIRef]]:
    """
    Obtiene todas las rutas jerárquicas desde una clase hasta la raíz.

    Args:
        graph (Graph): Grafo RDF/OWL.
        node (URIRef): Clase actual.
        visited (set, optional): Nodos ya visitados para evitar ciclos.

    Returns:
        list[list[URIRef]]: Lista de rutas desde raíz hasta la clase.
    """
    if visited is None:
        visited = set()
    if isinstance(node, BNode) or node in visited:
        return []

    visited.add(node)
    parent_paths = []
    has_parents = False

    for parent in graph.objects(node, RDFS.subClassOf):
        if isinstance(parent, BNode):
            continue
        has_parents = True
        sub_paths = get_all_paths(graph, parent, visited)
        for path in sub_paths:
            parent_paths.append(path + [node])

    if not has_parents:
        for equiv in graph.objects(node, OWL.equivalentClass):
            if isinstance(equiv, BNode):
                for intersect in graph.objects(equiv, OWL.intersectionOf):
                    for member in graph.items(intersect):
                        if isinstance(member, URIRef):
                            sub_paths = get_all_paths(graph, member, visited)
                            for path in sub_paths:
                                parent_paths.append(path + [node])
                    if parent_paths:
                        has_parents = True

    if not has_parents:
        return [[node]]

    return parent_paths


def extract_labels_with_hierarchy(file_path: str) -> list[dict]:
    """
    Extrae las clases OWL y sus etiquetas jerárquicas desde un archivo RDF/OWL.

    Args:
        file_path (str): Ruta al archivo RDF/OWL.

    Returns:
        list[dict]: Lista de diccionarios con URI y etiquetas jerárquicas.
    """
    result = []
    try:
        g = Graph()
        fmt = guess_format(file_path) or "xml"
        g.parse(file_path, format=fmt)

        total = sum(1 for _ in g.subjects(RDF.type, OWL.Class))
        logger.info(f"🧩 Procesando {total} clases en {file_path}")
        count = 0

        for cls in g.subjects(RDF.type, OWL.Class):
            count += 1
            if count % 100 == 0:
                logger.info(f"  → {count}/{total} clases")

            if isinstance(cls, BNode):
                continue

            paths = get_all_paths(g, cls)
            for path in paths:
                if any(isinstance(uri, BNode) for uri in path):
                    continue
                labels = []
                for uri in path:
                    label_values = list(g.objects(uri, RDFS.label))
                    if label_values:
                        labels.append(str(label_values[0]).strip())
                    elif isinstance(uri, URIRef):
                        labels.append(uri.split('#')[-1] if '#' in uri else uri.split('/')[-1])
                if labels:
                    result.append({
                        "Class": str(cls),
                        "Labels": labels
                    })

        del g
        gc.collect()

    except Exception as e:
        logger.warning(f"⚠️ Error procesando '{file_path}': {e}")

    return result


def extract_and_embed(files: list) -> tuple[str, str] | str:
    """
    Procesa múltiples archivos RDF/OWL, genera embeddings de jerarquías.

    Args:
        files (list): Lista de archivos subidos mediante Gradio.

    Returns:
        tuple[str, str] | str: Rutas a los archivos de metadatos y embeddings, o mensaje de error.
    """
    start = time.time()
    all_classes = []
    all_labels_concat = []
    all_files = []

    for file in files:
        logger.info(f"📄 Archivo cargado: {file.name}")
        classes = extract_labels_with_hierarchy(file.name)
        if not classes:
            return f"No se encontraron clases en {file.name}"

        for entry in classes:
            uri = entry["Class"]
            label_list = entry["Labels"]
            label_text = " > ".join(label_list)

            all_classes.append({
                "File": file.name,
                "Class": uri,
                "Labels": label_list,
                "Label_Text": label_text
            })
            all_labels_concat.append(label_text)
            all_files.append(os.path.basename(file.name))

    if not all_classes:
        return "No se encontraron clases."

    logger.info("🧠 Generando embeddings...")
    embeddings = model.encode(
        all_labels_concat,
        batch_size=4096,
        show_progress_bar=True,
        normalize_embeddings=False
    )
    logger.info("✅ Embeddings generados.")

    # Guardar metadatos
    with tempfile.NamedTemporaryFile(delete=False, prefix="metadata_", suffix=".tsv", mode='w', newline='') as meta_file:
        for filename, label in zip(all_files, all_labels_concat):
            meta_file.write(f"{filename} - {label}\n")
        meta_path = meta_file.name

    # Guardar vectores de embeddings
    with tempfile.NamedTemporaryFile(delete=False, prefix="embedding_", suffix=".tsv", mode='w', newline='') as embed_file:
        for vector in embeddings:
            embed_file.write("\t".join(map(str, vector)) + "\n")
        embed_path = embed_file.name
    
    end = time.time()
    print(f" Tiempo de ejecución: {end - start:.2f} segundos")
    return meta_path, embed_path


def launch_interface() -> None:
    """
    Lanza la interfaz Gradio para cargar archivos y procesar ontologías.
    """
    with gr.Blocks(theme="soft") as demo:
        file_input = gr.File(label="Archivos RDF/OWL", file_types=[".rdf", ".owl", ".xrdf"], file_count="multiple")
        run_button = gr.Button("Procesar")
        metadata_output = gr.File(label="metadata.tsv")
        embeddings_output = gr.File(label="embeddings.tsv")

        run_button.click(
            fn=extract_and_embed,
            inputs=[file_input],
            outputs=[metadata_output, embeddings_output]
        )

    demo.launch(share=True)


if __name__ == "__main__":
    launch_interface()
