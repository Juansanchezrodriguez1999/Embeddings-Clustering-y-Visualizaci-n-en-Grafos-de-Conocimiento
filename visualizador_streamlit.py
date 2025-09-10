import time
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from collections import defaultdict
from joblib import Parallel, delayed
import unicodedata
import colorsys
import re

# --- Configuración inicial ---
st.set_page_config(layout="wide")
st.title("📊 Visualización de Embeddings RDF/OWL")

# ------------------------------
# FUNCIONES AUXILIARES
# ------------------------------

def intensify_color(hex_color: str, factor: float = 1.2) -> str:
    """
    Aumenta la intensidad de un color hexadecimal.

    Args:
        hex_color (str): Color en formato hexadecimal.
        factor (float): Factor de intensificación.

    Returns:
        str: Nuevo color hexadecimal intensificado.
    """
    hex_color = hex_color.lstrip('#')
    r, g, b = [int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = min(1.0, l * factor)
    s = min(1.0, s * factor)
    r_new, g_new, b_new = colorsys.hls_to_rgb(h, l, s)
    return '#{:02x}{:02x}{:02x}'.format(int(r_new * 255), int(g_new * 255), int(b_new * 255))


def normalize_node_name(name: str) -> str:
    """
    Normaliza el nombre de un nodo eliminando acentos y símbolos.

    Args:
        name (str): Nombre del nodo.

    Returns:
        str: Nombre normalizado.
    """
    name = name.lower()
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = re.sub(r'[_\s]+', ' ', name)
    name = re.sub(r'[^\w\s]', '', name)
    return name.strip()


def parse_label(label: str) -> dict:
    """
    Extrae metadata estructurada desde una etiqueta RDF.

    Args:
        label (str): Etiqueta completa.

    Returns:
        dict: Diccionario con archivo, ruta y nombre del nodo.
    """
    try:
        file_part, path_part = label.split(" - ", 1)
        path_parts = path_part.split(" > ")
        node_name = path_parts[-1].strip()
        return {"file": file_part, "path": path_part, "node_name": node_name}
    except Exception:
        return {
            "file": "Desconocido",
            "path": label,
            "node_name": label.split(">")[-1].strip()
        }


def compute_score(k: int, reduced: np.ndarray) -> tuple:
    """
    Calcula la puntuación silhouette para un número de clusters.

    Args:
        k (int): Número de clusters.
        reduced (np.ndarray): Embeddings reducidos.

    Returns:
        tuple: (k, score, etiquetas del cluster)
    """
    model = KMeans(n_clusters=k, random_state=42, n_init='auto')
    labels = model.fit_predict(reduced)
    score = silhouette_score(reduced, labels)
    return k, score, labels


# ------------------------------
# CARGA DE DATOS
# ------------------------------

metadata_file = st.file_uploader("Sube el archivo de etiquetas (metadata.tsv)", type=["tsv"])
embedding_file = st.file_uploader("Sube el archivo de embeddings (embeddings.tsv)", type=["tsv"])

if metadata_file and embedding_file and st.button("Procesar embeddings y clustering"):
    start = time.time()

    # Leer y validar archivos
    raw_labels = metadata_file.read().decode("utf-8").splitlines()
    raw_labels = [label.strip() for label in raw_labels]
    embeddings = np.loadtxt(embedding_file, delimiter="\t")

    if len(raw_labels) != embeddings.shape[0]:
        st.error("La cantidad de etiquetas y vectores no coincide.")
        st.stop()

    # Metadata
    all_metadata = [parse_label(label) for label in raw_labels]

    # Reducción de dimensionalidad
    pca = PCA(n_components=3)
    reduced = pca.fit_transform(embeddings)

    # Clustering paralelo
    cluster_range = range(2, 11)
    results = Parallel(n_jobs=-1)(delayed(compute_score)(k, reduced) for k in cluster_range)

    scores = {}
    best_score = -1
    for k, score, labels in results:
        scores[k] = score
        if score > best_score:
            best_k = k
            best_score = score
            best_labels = labels

    final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init='auto')
    cluster_labels = final_kmeans.fit_predict(reduced)

    # Normalización de nombres
    norm_name_to_originals = defaultdict(set)
    norm_name_to_files = defaultdict(set)
    for m in all_metadata:
        norm = normalize_node_name(m["node_name"])
        norm_name_to_originals[norm].add(m["node_name"])
        norm_name_to_files[norm].add(m["file"])

    mapped_norm_names = [n for n, f in norm_name_to_files.items() if len(f) > 1]
    norm_to_display = {n: sorted(norm_name_to_originals[n])[0] for n in mapped_norm_names}

    # Construcción de DataFrame
    df = pd.DataFrame(all_metadata)
    df['x'], df['y'], df['z'] = reduced[:, 0], reduced[:, 1], reduced[:, 2]
    df['cluster'] = cluster_labels

    # Guardar estado
    st.session_state.update({
        'processed': True,
        'df': df,
        'scores': scores,
        'best_k': best_k,
        'best_score': best_score,
        'raw_labels': raw_labels,
        'all_metadata': all_metadata,
        'reduced': reduced,
        'norm_maps': {
            'originals': norm_name_to_originals,
            'files': norm_name_to_files,
            'display': norm_to_display
        }
    })

# ------------------------------
# VISUALIZACIÓN INTERACTIVA
# ------------------------------

if st.session_state.get('processed'):

    df = st.session_state['df']
    scores = st.session_state['scores']
    best_k = st.session_state['best_k']
    norm_maps = st.session_state['norm_maps']
    all_metadata = st.session_state['all_metadata']

    all_node_names = sorted({m["node_name"] for m in all_metadata})
    selected_nodes = st.multiselect("Buscar nodo(s):", all_node_names)

    mapped_nodes_display = sorted(norm_maps['display'].values())
    st.markdown(f"**Hay {len(mapped_nodes_display)} mappings.**")
    selected_mapped_display = st.multiselect("Selecciona mapping:", mapped_nodes_display)

    selected_mapped_real_names = {
        name
        for display in selected_mapped_display
        for name in norm_maps['originals'][normalize_node_name(display)]
    }

    selected_set = set(selected_nodes)

    def classify_group(row):
        if row["node_name"] in selected_set:
            return "Seleccionados"
        elif row["node_name"] in selected_mapped_real_names:
            return "Mapeados"
        return "Otros"

    df['group'] = df.apply(classify_group, axis=1)

    # --- Visualización 3D ---
    st.subheader("Visualización combinada: Clustering + Selección/Mapping")
    fig = go.Figure()
    cluster_colors = px.colors.qualitative.Bold

    # Puntos por cluster
    for i in range(best_k):
        df_cluster = df[df['cluster'] == i]
        df_otros = df_cluster[df_cluster["group"] == "Otros"]
        if not df_otros.empty:
            fig.add_trace(go.Scatter3d(
                x=df_otros['x'], y=df_otros['y'], z=df_otros['z'],
                mode='markers',
                marker=dict(size=3, color=cluster_colors[i % len(cluster_colors)], opacity=0.4),
                text=df_otros.apply(lambda r: f"<b>{r['node_name']}</b><br>Archivo: {r['file']}<br>Ruta: {r['path']}", axis=1),
                hoverinfo='text',
                name=f"Cluster {i+1}"
            ))

    # Puntos seleccionados
    for _, row in df[df['group'] == "Seleccionados"].iterrows():
        fig.add_trace(go.Scatter3d(
            x=[row['x']], y=[row['y']], z=[row['z']],
            mode='markers',
            marker=dict(size=10, color=cluster_colors[row['cluster'] % len(cluster_colors)],
                        symbol="diamond", line=dict(width=2, color='black')),
            text=f"<b>{row['node_name']}</b><br>Archivo: {row['file']}<br>Ruta: {row['path']}",
            hoverinfo='text',
            name=f"Seleccionado - {row['node_name']} (Cluster {row['cluster']+1})"
        ))

    # Mapeados y líneas entre ellos
    shown_labels = set()
    name_file_to_coords = {(r['node_name'], r['file']): (r['x'], r['y'], r['z']) for _, r in df.iterrows()}

    for display in selected_mapped_display:
        norm = normalize_node_name(display)
        mapped_names = norm_maps['originals'][norm]
        mapped_files = norm_maps['files'][norm]

        # Puntos mapeados
        for name in mapped_names:
            df_map = df[df["node_name"] == name]
            for _, row in df_map.iterrows():
                fig.add_trace(go.Scatter3d(
                    x=[row['x']], y=[row['y']], z=[row['z']],
                    mode='markers',
                    marker=dict(size=8, color=cluster_colors[row['cluster'] % len(cluster_colors)],
                                symbol="square", line=dict(width=2, color='black')),
                    text=f"<b>{row['node_name']}</b><br>Archivo: {row['file']}<br>Ruta: {row['path']}",
                    hoverinfo='text',
                    name=f"{display} (Cluster {row['cluster']+1})",
                    legendgroup=display
                ))

        # Líneas entre pares
        coords = [name_file_to_coords[(n, f)] for n in mapped_names for f in mapped_files if (n, f) in name_file_to_coords]
        for i in range(len(coords)):
            for j in range(i+1, len(coords)):
                p1, p2 = coords[i], coords[j]
                show_legend = norm not in shown_labels
                fig.add_trace(go.Scatter3d(
                    x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]],
                    mode='lines',
                    line=dict(color='black', width=3),
                    name=display if show_legend else None,
                    showlegend=show_legend,
                    hoverinfo='none',
                    legendgroup=display
                ))
                shown_labels.add(norm)

    fig.update_layout(height=800, scene=dict(aspectmode="data"))
    st.plotly_chart(fig, use_container_width=True)

    # --- Tablas complementarias ---
    st.subheader("Tabla de mappings detectados")
    mapping_rows = [
        {
            "Nombre normalizado": norm,
            "Variantes encontradas": ", ".join(sorted(names)),
            "Archivos": ", ".join(sorted(norm_maps['files'][norm]))
        }
        for norm, names in norm_maps['originals'].items()
        if len(norm_maps['files'][norm]) > 1
    ]
    st.dataframe(pd.DataFrame(mapping_rows), use_container_width=True)

    st.subheader("Silhouette Scores por número de clusters")
    df_scores = pd.DataFrame(list(scores.items()), columns=["Número de clusters", "Silhouette Score"])
    st.dataframe(df_scores.style.background_gradient(cmap="Blues"), use_container_width=True)
    end = time.time()
    print(f" Tiempo de ejecución: {end - start:.2f} segundos")
