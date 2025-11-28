import os
import io
import re
import requests
import pandas as pd
import streamlit as st
from typing import List, Tuple

## Trabajo DATA
def cargar_csv(origen: str) -> pd.DataFrame:
    return pd.read_csv(origen)

#df=cargar_csv("tabla_p1_g2.csv")

def normalizar_texto(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def separar_parrafos(texto: str) -> List[str]:
    partes = [p.strip() for p in str(texto).split('\n') if p and p.strip()]
    return partes


def tokenizar(texto: str) -> List[str]:
    return re.findall(r"[a-záéíóúñ]+", texto.lower())


def frecuencia_palabra(textos: List[str], consulta: str) -> int:
    q = consulta.lower()
    total = 0
    for t in textos:
        tokens = tokenizar(t)
        total += sum(1 for tok in tokens if tok == q)
    return total


def suma_frecuencias_tokens(texto: str, oracion: str) -> int:
    """Calcula la suma de frecuencias de cada token de la oración en el texto dado."""
    tokens_oracion = tokenizar(oracion)
    tokens_texto = tokenizar(texto)
    contador = {}
    for tok in tokens_texto:
        contador[tok] = contador.get(tok, 0) + 1
    suma = sum(contador.get(tok, 0) for tok in tokens_oracion)
    return suma


def coseno(a: List[float], b: List[float]) -> float:
    import math
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(y*y for y in b))
    return (dot / (na * nb)) if na and nb else 0.0


def construir_tfidf(parrafos: List[str]):
    docs = [tokenizar(p) for p in parrafos]
    vocab = {}
    for doc in docs:
        for w in doc:
            if w not in vocab:
                vocab[w] = len(vocab)
    tf = []
    for doc in docs:
        counts = {}
        for w in doc:
            counts[w] = counts.get(w, 0) + 1
        largo = max(1, len(doc))
        vec = [counts.get(w, 0)/largo for w in vocab]
        tf.append(vec)
    import math
    df = [0]*len(vocab)
    for i, w in enumerate(vocab):
        df[i] = sum(1 for doc in docs if w in doc)
    idf = [math.log((1+len(docs))/(1+df_i)) + 1 for df_i in df]
    tfidf = []
    for vec in tf:
        tfidf.append([x*y for x, y in zip(vec, idf)])
    return vocab, tfidf


def vectorizar_consulta(q: str, vocab: dict) -> List[float]:
    tokens = tokenizar(q)
    counts = {}
    for w in tokens:
        counts[w] = counts.get(w, 0) + 1
    largo = max(1, len(tokens))
    vec = [counts.get(w, 0)/largo for w in vocab]
    return vec

## PAGINA
st.set_page_config(page_title="IMA357 - Problema 3", layout="wide")

st.title("Problema 3 - Buscador en CSV")

st.markdown(
    """
    Carga el CSV de Temuco y permite:
    - Buscar la frecuencia de una palabra por documento (título y texto).
    - Ingresar una oración y encontrar los párrafos más similares (coseno).
    """
)

if "csv" not in st.session_state:
    try:
        st.session_state["csv"] = cargar_csv("cuerpo_documentos_p2_gr_2.csv")
    except Exception as e:
        st.error(f"No se pudo cargar el CSV: {e}")

df = st.session_state.get("csv")
if df is not None:
    columnas = {"topico", "titular", "texto", "fecha_publicada", "nr_parrafos"}
    if not columnas.issubset(set(df.columns)):
        st.error("El CSV no contiene las columnas requeridas: topico, titular, texto, fecha_publicada, nr_parrafos")
    else:
        st.success(f"CSV cargado: {len(df)} filas")
        st.dataframe(df.head(10), use_container_width=True)

        tab1, tab2, tab3 = st.tabs(["Frecuencia de palabra", "Similitud oración vs párrafos", "Suma frecuencias de tokens"]) 

        with tab1:
            st.subheader("Frecuencia de palabra por documento")
            palabra = st.text_input("Palabra a buscar", value="temuco")
            if st.button("Calcular frecuencia"):
                resultados = []
                for idx, row in df.iterrows():
                    textos = [normalizar_texto(row.get("titular", "")), normalizar_texto(row.get("texto", ""))]
                    freq = frecuencia_palabra(textos, palabra)
                    resultados.append({
                        "topico": row.get("topico", ""),
                        "titular": row.get("titular", ""),
                        "fecha_publicada": row.get("fecha_publicada", ""),
                        "frecuencia": freq
                    })
                out = pd.DataFrame(resultados).sort_values(by=["frecuencia"], ascending=False)
                st.dataframe(out, use_container_width=True)
                mejor_fila = out.iloc[0]

                # Extraer los valores correctos
                topico_doc = mejor_fila["topico"]
                titular_doc = mejor_fila["titular"]
                mas_frecuencia = mejor_fila["frecuencia"]

                st.markdown("### Resultado:")
                st.write(
                    f"El párrafo más similar es del documento: "
                    f"\n\nEl titular : **{titular_doc}**, \n\nCon una similitud coseno de "
                    f"**{round(mas_frecuencia, 4)}**."
                )

        with tab2:
            st.subheader("Párrafos más similares a la oración")
            oracion = st.text_area("Oración", value="Temuco avanza en movilidad y seguridad")
            top_k = st.number_input("Cantidad de resultados", min_value=1, max_value=50, value=10)
            if st.button("Buscar"):
                registros: List[Tuple[int, str, str, str]] = []
                for idx, row in df.iterrows():
                    for p in separar_parrafos(row.get("texto", "")):
                        registros.append((idx, row.get("topico", ""), row.get("titular", ""), p))
                parrafos = [r[3] for r in registros]
                if not parrafos:
                    st.warning("No hay párrafos para comparar.")
                else:
                    vocab, tfidf = construir_tfidf(parrafos)
                    q_vec = vectorizar_consulta(oracion, vocab)
                    sims = [coseno(q_vec, vec) for vec in tfidf]
                    ranked = sorted(zip(registros, sims), key=lambda x: x[1], reverse=True)[:top_k]
                    filas = []
                    for (idx, topico, titular, p), score in ranked:
                        filas.append({
                            "topico": topico,
                            "titular": titular,
                            "similaridad_coseno": round(score, 4),
                            "parrafo": p
                        })
                    mejor_registro, mejor_score = ranked[0]     # Porque ranked ya viene ordenado
                    idx_doc, topico_doc, titular_doc, parrafo_doc = mejor_registro
                    st.dataframe(pd.DataFrame(filas), use_container_width=True)
                    st.markdown("### Resultado:")
                    st.write(
                    f"El párrafo más similar es del documento: "
                    f"\n\nEl titular : **{titular_doc}**, \n\nCon una similitud coseno de "
                    f"**{round(mejor_score, 4)}**."
                )

        with tab3:
            st.subheader("Documento con mayor suma de frecuencias de tokens")
            oracion_freq = st.text_area("Oración para suma de frecuencias", value="terrible universidad aquella", key="oracion_freq")
            if st.button("Calcular suma de frecuencias"):
                resultados = []
                for idx, row in df.iterrows():
                    texto_completo = normalizar_texto(row.get("titular", "")) + " " + normalizar_texto(row.get("texto", ""))
                    suma = suma_frecuencias_tokens(texto_completo, oracion_freq)
                    resultados.append({
                        "topico": row.get("topico", ""),
                        "titular": row.get("titular", ""),
                        "suma_frecuencias": suma
                    })
                out = pd.DataFrame(resultados).sort_values(by=["suma_frecuencias"], ascending=False)
                st.dataframe(out, use_container_width=True)
                mejor_fila = out.iloc[0]
                topico_doc = mejor_fila["topico"]
                titular_doc = mejor_fila["titular"]
                suma_max = mejor_fila["suma_frecuencias"]
                st.markdown("### Resultado:")
                st.write(
                    f"El documento con mayor suma de frecuencias es: "
                    f"\n\n**Tópico:** {topico_doc}"
                    f"\n\n**Titular:** {titular_doc}"
                    f"\n\n**Suma de frecuencias:** {suma_max}"
                )
else:
    st.info("Carga el CSV desde la barra lateral para comenzar.")
