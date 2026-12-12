import re
import numpy as np
import pymorphy3
import streamlit as st
from scipy.optimize import linear_sum_assignment
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components

morph = pymorphy3.MorphAnalyzer()
STOP_POS = {'PREP', 'CONJ', 'PRCL', 'INTJ'}


def lemmatize_and_clean(text):
    words = re.findall(r'[а-яёa-z]+', text.lower())
    lemmas = []
    for word in words:
        parsed_word = morph.parse(word)[0]
        if parsed_word.tag.POS not in STOP_POS:
            if parsed_word.normal_form not in lemmas:
                lemmas.append(parsed_word.normal_form)
    return lemmas


RU_EN_VARIANTS = {
    "алгоритм": ["algorithm", "procedure", "routine", "method"],
    "сеть": ["network", "net", "grid", "web"],
    "ключ": ["key", "clue", "toggle", "wrench"],
    "граф": ["graph", "chart", "plot", "network"],
    "данные": ["data", "information", "dataset", "records"],
    "слово": ["word", "term", "expression", "vocabulary"],
    "язык": ["language", "tongue", "speech", "idiom"],
    "программа": ["program", "software", "application", "script"],
    "дерево": ["tree", "hierarchy", "branch", "timber"],
    "узел": ["node", "knot", "hub", "joint"],
    "связь": ["link", "connection", "relation", "bond"],
    "система": ["system", "framework", "scheme", "structure"],
    "память": ["memory", "storage", "cache", "recollection"],
    "код": ["code", "cipher", "source", "encoding"],
    "файл": ["file", "document", "record", "archive"],
    "окно": ["window", "pane", "frame", "opening"],
    "время": ["time", "period", "duration", "epoch"],
    "человек": ["person", "human", "individual", "man"],
    "мир": ["world", "peace", "globe", "realm"],
    "книга": ["book", "volume", "manual", "publication"],
    "вода": ["water", "liquid", "stream", "aqua"],
    "огонь": ["fire", "flame", "blaze", "spark"],
    "свет": ["light", "glow", "beam", "illumination"],
    "работа": ["work", "job", "task", "operation"],
    "город": ["city", "town", "urban", "metropolis"],
    "перевод": ["translation", "rendering", "version", "transfer"],
    "текст": ["text", "passage", "script", "content"],
}

EN_RU_VARIANTS = {
    "algorithm": ["алгоритм", "процедура", "метод"],
    "network": ["сеть", "граф", "структура"],
    "key": ["ключ", "основа", "шифр"],
    "graph": ["граф", "схема", "диаграмма"],
    "data": ["данные", "информация", "сведения"],
    "word": ["слово", "термин", "лексема"],
    "language": ["язык", "речь"],
    "program": ["программа", "приложение", "код"],
    "tree": ["дерево", "иерархия"],
    "node": ["узел", "вершина"],
    "link": ["связь", "ссылка", "соединение"],
    "system": ["система", "структура"],
    "memory": ["память", "хранилище"],
    "code": ["код", "шифр"],
    "file": ["файл", "документ"],
    "window": ["окно", "область"],
    "time": ["время", "период"],
    "person": ["человек", "лицо"],
    "мир": ["мир"],
    "world": ["мир", "земля"],
    "book": ["книга", "том"],
    "water": ["вода"],
    "fire": ["огонь", "пламя"],
    "light": ["свет", "луч"],
    "work": ["работа", "труд", "задача"],
    "city": ["город"],
    "translation": ["перевод"],
    "text": ["текст"],
}


def similarity_score(src_lemma, tgt_word, direction="ru2en"):
    src = src_lemma.lower()
    tgt = tgt_word.lower()

    if direction == "ru2en":
        variants = [v.lower() for v in RU_EN_VARIANTS.get(src, [])]
    else:
        variants = [v.lower() for v in EN_RU_VARIANTS.get(src, [])]

    if not variants:
        return 0.0

    if tgt == variants[0]:
        base = 1.0
    elif tgt in variants:
        idx = variants.index(tgt)
        base = max(0.55, 0.85 - 0.1 * idx)
    else:
        base = 0.0

    return round(base, 3)


def build_candidate_pool(src_lemmas, direction="ru2en", k_per_lemma=3):
    pool = []
    seen = set()
    for lemma in src_lemmas:
        if direction == "ru2en":
            variants = RU_EN_VARIANTS.get(lemma, [lemma])[:k_per_lemma]
        else:
            variants = EN_RU_VARIANTS.get(lemma, [lemma])[:k_per_lemma]
        for cand in variants:
            low = cand.lower()
            if low not in seen:
                seen.add(low)
                pool.append(cand)
    return pool


def seu_align(src_lemmas, tgt_candidates, direction="ru2en", top_k=1):
    """
    Выравнивание SEU, венгерский алгоритм
    """
    if not src_lemmas or not tgt_candidates:
        return []

    n_src = len(src_lemmas)
    n_tgt = len(tgt_candidates)
    sim_matrix = np.zeros((n_src, n_tgt), dtype=float)

    for i, s_lem in enumerate(src_lemmas):
        for j, t_word in enumerate(tgt_candidates):
            sim_matrix[i, j] = similarity_score(s_lem, t_word, direction=direction)

    working = sim_matrix.copy()
    alignments = []

    for rank in range(1, top_k + 1):
        cost = 1.0 - working
        row_ind, col_ind = linear_sum_assignment(cost)
        added = 0
        for r, c in zip(row_ind, col_ind):
            score = float(sim_matrix[r, c])
            if score >= 0.35:
                alignments.append({
                    "src": src_lemmas[r],
                    "tgt": tgt_candidates[c],
                    "score": round(score, 3),
                    "rank": rank
                })
                working[r, c] = -1.0
                added += 1
        if added == 0:
            break

    return alignments


def build_translation_graph(alignments, direction="ru2en"):
    G = nx.Graph()
    src_color = "#C42222" if direction == "ru2en" else "#4ECDC4"
    tgt_color = "#4ECDC4" if direction == "ru2en" else "#C42222"

    for item in alignments:
        s = item["src"]
        t = item["tgt"]
        sc = item["score"]

        if not G.has_node(s):
            G.add_node(s, label=s, color=src_color, title="Исходная лемма", size=24)
        if not G.has_node(t):
            G.add_node(t, label=t, color=tgt_color, title="Кандидат перевода (SEU)", size=20)

        G.add_edge(
            s,
            t,
            weight=sc,
            label=str(sc),
            title=f"Назначение SEU (ранг {item['rank']}), вес: {sc}",
            color="#000000"
        )
    return G


st.set_page_config(page_title="Переводчик и граф выравнивания SEU", layout="wide")
st.title("Переводчик с построением многоязычного графа (выравнивание SEU)")

with st.sidebar:
    st.header("Параметры перевода")
    direction_label = st.selectbox("Направление перевода:", ["RU -> EN", "EN -> RU"])
    direction = "ru2en" if direction_label == "RU -> EN" else "en2ru"

    default_text = "алгоритмы, сети, ключами, программы" if direction == "ru2en" else "algorithm, network, key, program"
    user_input = st.text_area("Введите слова или текст:", value=default_text)

    top_k = st.slider("Введите максимум значений для леммы:", 1, 4, 1)
    run_btn = st.button("Перевести и построить граф", type="primary")

if run_btn:
    lemmas = lemmatize_and_clean(user_input)
    if not lemmas:
        st.warning("Введите хотя бы одно значимое слово.")
    else:
        candidates = build_candidate_pool(lemmas, direction=direction, k_per_lemma=max(3, top_k))
        alignments = seu_align(lemmas, candidates, direction=direction, top_k=top_k)
        G = build_translation_graph(alignments, direction=direction)

        col1, col2 = st.columns([1.3, 1])

        with col1:
            st.subheader("Многоязычный граф выравнивания")
            if len(G.nodes) == 0:
                st.info("Подходящих пар выравнивания не найдено.")
            else:
                net = Network(height="480px", width="100%", bgcolor="#ffffff", font_color="black")
                net.from_nx(G)
                net.inherit_edge_colors(False)
                net.repulsion(node_distance=150, spring_length=160)
                net.save_graph("seu_graph.html")
                with open("seu_graph.html", "r", encoding="utf-8") as f:
                    components.html(f.read(), height=500)

        with col2:
            st.subheader("Результат перевода (SEU)")
            if not alignments:
                st.info("Нет назначений с весом >= 0.35.")
            else:
                for src_lem in lemmas:
                    matches = [a for a in alignments if a["src"] == src_lem]
                    if matches:
                        translations_str = ", ".join(f"**{m['tgt']}** *(вес {m['score']})*" for m in matches)
                        st.markdown(f"- `{src_lem}` → {translations_str}")
                    else:
                        st.markdown(f"- `{src_lem}` → *совпадений не найдено*")

                st.divider()
                st.caption("Сводная таблица назначений:")
                st.dataframe(
                    [
                        {
                            "Исходная лемма": a["src"],
                            "Перевод": a["tgt"],
                            "Ранг": a["rank"],
                            "Вес SEU": a["score"],
                        }
                        for a in alignments
                    ],
                    use_container_width=True,
                )
