import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Pynite import FEModel3D
import itertools
import io
import time
import threading

st.set_page_config(
    page_title="Optimización de Riostras",
    layout="wide",
    page_icon=None,
    initial_sidebar_state="expanded"
)

# ─── Session State ──────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

if "frame_info" not in st.session_state:
    st.session_state.frame_info = None

if "selected_combo" not in st.session_state:
    st.session_state.selected_combo = 0

if "analysis_run" not in st.session_state:
    st.session_state.analysis_run = False

if "cancel_analysis" not in st.session_state:
    st.session_state.cancel_analysis = False

# ─── Node & Frame helpers ──────────────────────────────────────

def node_id(story, bay, stories, bays):
    return story * (bays + 1) + bay + 1

def generate_frame(stories, bays, h, w):
    nodes = []
    for i in range(stories + 1):
        for j in range(bays + 1):
            nodes.append({"id": node_id(i, j, stories, bays),
                          "x": j * w, "y": i * h})

    elements = []
    eid = 1
    for i in range(stories):
        for j in range(bays + 1):
            elements.append({"id": eid, "type": "column",
                             "start": node_id(i, j, stories, bays),
                             "end": node_id(i + 1, j, stories, bays)})
            eid += 1
    for i in range(stories + 1):
        for j in range(bays):
            elements.append({"id": eid, "type": "beam",
                             "start": node_id(i, j, stories, bays),
                             "end": node_id(i, j + 1, stories, bays)})
            eid += 1

    panels = []
    for i in range(stories):
        for j in range(bays):
            panels.append({
                "story": i, "bay": j,
                "bl": node_id(i, j, stories, bays),
                "br": node_id(i, j + 1, stories, bays),
                "tl": node_id(i + 1, j, stories, bays),
                "tr": node_id(i + 1, j + 1, stories, bays),
            })

    return nodes, elements, panels


def nodo_superior_derecho(stories, bays):
    return node_id(stories, bays, stories, bays)


# ─── PyNite builder ────────────────────────────────────────────

def build_model(nodes, elements, panels, pattern, props, loads, brace_type):
    m = FEModel3D()
    for n in nodes:
        m.add_node(f"N{n['id']}", n["x"], n["y"], 0)

    E_col, A_col, I_col = props["col_E"], props["col_A"], props["col_I"]
    E_beam, A_beam, I_beam = props["beam_E"], props["beam_A"], props["beam_I"]
    E_br, A_br, I_br = props["br_E"], props["br_A"], props["br_I"]
    nu = 0.3

    m.add_material("MatCol", E_col, E_col / (2 * (1 + nu)), nu, 0)
    m.add_section("SecCol", A_col, I_col, I_col, max(2 * I_col, 1e-12))

    m.add_material("MatBeam", E_beam, E_beam / (2 * (1 + nu)), nu, 0)
    m.add_section("SecBeam", A_beam, I_beam, I_beam, max(2 * I_beam, 1e-12))

    m.add_material("MatBr", E_br, E_br / (2 * (1 + nu)), nu, 0)
    m.add_section("SecBr", A_br, I_br, I_br, max(2 * I_br, 1e-12))

    for e in elements:
        t = e["type"]
        mat = "MatCol" if t == "column" else "MatBeam"
        sec = "SecCol" if t == "column" else "SecBeam"
        m.add_member(f"M{e['id']}", f"N{e['start']}", f"N{e['end']}", mat, sec)

    bid = 9000
    for idx, val in enumerate(pattern):
        if val and idx < len(panels):
            p = panels[idx]
            if brace_type in ("Diagonal /", "X"):
                m.add_member(f"BR{bid}", f"N{p['bl']}", f"N{p['tr']}", "MatBr", "SecBr")
                bid += 1
            if brace_type in ("Diagonal \\", "X"):
                m.add_member(f"BR{bid}", f"N{p['br']}", f"N{p['tl']}", "MatBr", "SecBr")
                bid += 1

    for j in range(props["bays"] + 1):
        nid = node_id(0, j, props["stories"], props["bays"])
        m.def_support(f"N{nid}", True, True, True, True, True, True)

    for ld in loads:
        m.add_node_load(f"N{ld['node_id']}", "FX", ld["fx"])

    m.analyze_linear(log=False)
    return m


def get_deformation(model, node_id):
    n = model.nodes[f"N{node_id}"]
    dx = n.DX["Combo 1"] if isinstance(n.DX, dict) else float(n.DX or 0)
    dy = n.DY["Combo 1"] if isinstance(n.DY, dict) else float(n.DY or 0)
    return np.sqrt(dx**2 + dy**2) * 1000


# ─── Visualization ──────────────────────────────────────────────

def plot_frame(nodes, elements, panels, pattern, stories, bays, props, loads=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("white")

    for e in elements:
        n1 = next(n for n in nodes if n["id"] == e["start"])
        n2 = next(n for n in nodes if n["id"] == e["end"])
        ax.plot([n1["x"], n2["x"]], [n1["y"], n2["y"]],
                color="#2c3e50", linewidth=2.5, zorder=2)

    bid = 9000
    for idx, val in enumerate(pattern):
        if val and idx < len(panels):
            p = panels[idx]
            btype = props.get("brace_type", "Diagonal /")
            if btype in ("Diagonal /", "X"):
                n1 = next(n for n in nodes if n["id"] == p["bl"])
                n2 = next(n for n in nodes if n["id"] == p["tr"])
                ax.plot([n1["x"], n2["x"]], [n1["y"], n2["y"]],
                        color="#e74c3c", linewidth=2, linestyle="--", zorder=3)
            if btype in ("Diagonal \\", "X"):
                n1 = next(n for n in nodes if n["id"] == p["br"])
                n2 = next(n for n in nodes if n["id"] == p["tl"])
                ax.plot([n1["x"], n2["x"]], [n1["y"], n2["y"]],
                        color="#e74c3c", linewidth=2, linestyle="--", zorder=3)
            bid += 1

    for n in nodes:
        ax.plot(n["x"], n["y"], "o", color="#e74c3c", markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, zorder=5)
        ax.text(n["x"] + 0.15, n["y"] + 0.15, f"N{n['id']}",
                fontsize=8, fontweight="bold", color="#1a252f", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffeaa7",
                          edgecolor="#fdcb6e", linewidth=0.7, alpha=0.9))

    for j in range(props["bays"] + 1):
        nid = node_id(0, j, stories, bays)
        n = next(x for x in nodes if x["id"] == nid)
        ax.plot(n["x"], n["y"] - props["h"] * 0.06, "^", color="#27ae60",
                markersize=12, zorder=4)

    if loads:
        s = max(props["h"], props["w"])
        arrow_len = s * 0.22
        hw = s * 0.065
        hl = s * 0.065
        for ld in loads:
            fn = next((n for n in nodes if n["id"] == ld["node_id"]), None)
            if fn is None:
                continue
            fx = ld["fx"]
            if abs(fx) < 1e-10:
                continue
            sign = 1 if fx > 0 else -1
            ax.arrow(fn["x"] - sign * arrow_len, fn["y"],
                     sign * arrow_len, 0,
                     head_width=hw, head_length=hl,
                     fc="#8e44ad", ec="#8e44ad", linewidth=2.5,
                     length_includes_head=True, zorder=10)
            tail_x = fn["x"] - sign * (arrow_len + hl * 0.8)
            ax.text(tail_x, fn["y"] + hw * 1.3,
                    f"{abs(fx):.1f} kN", fontsize=9, color="#6c3483",
                    fontweight="bold", ha="center", zorder=10)

    xs = [n["x"] for n in nodes]
    ys = [n["y"] for n in nodes]
    pad_x = max(max(xs) * 0.1, 0.5)
    pad_y = max(max(ys) * 0.12, 0.5)
    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    ax.set_ylim(min(ys) - pad_y * 2, max(ys) + pad_y)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, alpha=0.2)
    ax.set_title("Estructura con Riostras", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_comparison(df):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_facecolor("#f8f9fa")
    colors = ["#27ae60" if r else "#e74c3c" for r in df["Cumple"]]
    bars = ax.bar(range(len(df)), df["Deformacion (mm)"], color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(y=df["Max Permitido (mm)"].iloc[0], color="#f39c12", linewidth=2,
               linestyle="--", label=f'Max: {df["Max Permitido (mm)"].iloc[0]:.2f} mm')
    ax.set_xlabel("Configuración #")
    ax.set_ylabel("Deformación (mm)")
    ax.set_title("Deformación por Configuración", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.2, axis="y")
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="#27ae60", label="Cumple"),
                       Patch(facecolor="#e74c3c", label="No cumple")]
    ax.legend(handles=legend_elements, loc="upper right")
    plt.tight_layout()
    return fig


# ─── App UI ─────────────────────────────────────────────────────

st.title("Optimización de Riostras")
st.markdown("Evalúa combinaciones de arriostramiento para encontrar configuraciones que cumplan con la deformación máxima admisible en un nodo.")

# ─── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuración del Pórtico")

    col1, col2 = st.columns(2)
    stories = col1.number_input("Pisos", 1, 20, 3)
    bays = col2.number_input("Vanos", 1, 4, 2)
    h = col1.number_input("Altura piso (m)", 0.5, 10.0, 3.0, step=0.5)
    w = col2.number_input("Ancho vano (m)", 0.5, 10.0, 4.0, step=0.5)

    st.divider()
    st.header("Propiedades")

    with st.expander("Columnas", expanded=False):
        col_E = st.number_input("E col (kN/m²)", 1e6, 1e9, 200e6, step=1e6, format="%.0f")
        col_A = st.number_input("A col (m²)", 0.001, 1.0, 0.02, step=0.001, format="%.4f")
        col_I = st.number_input("I col (m⁴)", 1e-6, 1.0, 0.002, step=0.0001, format="%.5f")

    with st.expander("Vigas", expanded=False):
        beam_E = st.number_input("E viga (kN/m²)", 1e6, 1e9, 200e6, step=1e6, format="%.0f")
        beam_A = st.number_input("A viga (m²)", 0.001, 1.0, 0.015, step=0.001, format="%.4f")
        beam_I = st.number_input("I viga (m⁴)", 1e-6, 1.0, 0.0015, step=0.0001, format="%.5f")

    with st.expander("Riostras", expanded=False):
        br_E = st.number_input("E riostra (kN/m²)", 1e6, 1e9, 200e6, step=1e6, format="%.0f")
        br_A = st.number_input("A riostra (m²)", 0.001, 1.0, 0.005, step=0.001, format="%.4f")
        br_I = st.number_input("I riostra (m⁴)", 1e-6, 1.0, 1e-5, step=1e-5, format="%.6f")

    brace_type = st.selectbox("Tipo de riostra",
                              ["Diagonal /", "Diagonal \\", "X", "Todos"],
                              help="Diagonal / : del inferior izquierdo al superior derecho. Diagonal \\ : del inferior derecho al superior izquierdo. X : ambas diagonales. Todos: prueba los 3 tipos.")

    total_panels = stories * bays

    usar_todas_cant = st.checkbox("Usar todas las cantidades de riostras", value=True,
                                  help="Si activas esta opción, se probarán desde 1 hasta N riostras. Si la desactivas, puedes elegir una cantidad fija.")

    if usar_todas_cant:
        brace_count = "todas"
    else:
        brace_count = st.number_input("Cantidad de riostras", 1, total_panels, max(1, total_panels // 2),
                                      key="brace_count")

    st.divider()
    st.header("Cargas")

    lateral_loads = []
    for i in range(1, stories + 1):
        fx = st.number_input(f"Fx Piso {i} (kN) — N{node_id(i, 0, stories, bays)}",
                             -5000.0, 5000.0, 150.0 * (i + 1), step=1.0, key=f"load_{i}")
        lateral_loads.append({"node_id": node_id(i, 0, stories, bays), "fx": fx})

    st.divider()
    st.header("Criterio")

    target_node = st.number_input("Nodo a evaluar",
                                   1, (stories + 1) * (bays + 1),
                                   nodo_superior_derecho(stories, bays),
                                   help="ID del nodo donde se medirá la deformación.")

    max_def = st.number_input("Deformación máxima (mm)", 0.1, 500.0, 25.0, step=1.0,
                              help="Deformación total máxima permitida en el nodo.")

    st.caption(f"Paneles: {total_panels}")

    props = {
        "stories": stories, "bays": bays, "h": h, "w": w,
        "col_E": col_E, "col_A": col_A, "col_I": col_I,
        "beam_E": beam_E, "beam_A": beam_A, "beam_I": beam_I,
        "br_E": br_E, "br_A": br_A, "br_I": br_I,
        "brace_type": brace_type,
    }

    run_btn = st.button("▶ Ejecutar Análisis", type="primary", use_container_width=True)

# ─── Main Area ─────────────────────────────────────────────────

with st.expander("Numeración de nodos", expanded=False):
    preview_nodes, preview_elems, preview_panels = generate_frame(stories, bays, h, w)
    fig_preview = plot_frame(preview_nodes, preview_elems, preview_panels,
                             [False] * total_panels, stories, bays,
                             {**props, "brace_type": brace_type},
                             loads=lateral_loads)
    st.pyplot(fig_preview)
    plt.close(fig_preview)

if run_btn:
    st.session_state.cancel_analysis = False
    st.session_state.results = None
    st.session_state.analysis_run = False

    nodes, elements, panels = generate_frame(stories, bays, h, w)
    st.session_state.frame_info = (nodes, elements, panels)
    st.session_state.lateral_loads = lateral_loads

    brace_types_to_try = (["Diagonal /", "Diagonal \\", "X"] if brace_type == "Todos"
                          else [brace_type])

    if usar_todas_cant:
        counts_to_try = list(range(1, total_panels + 1))
    else:
        counts_to_try = [brace_count]

    combos_list = []
    for bt in brace_types_to_try:
        for k in counts_to_try:
            if k > total_panels:
                continue
            for combo_indices in itertools.combinations(range(total_panels), k):
                combos_list.append((bt, k, combo_indices))
                if len(combos_list) >= 8000:
                    break
            if len(combos_list) >= 8000:
                break
        if len(combos_list) >= 8000:
            break

    progress_bar = st.progress(0, text="Iniciando...")
    rows = []
    total = len(combos_list)
    start_time = time.time()

    for idx, (bt, k, combo_indices) in enumerate(combos_list):
        pattern = [False] * total_panels
        for ci in combo_indices:
            pattern[ci] = True
        try:
            model = build_model(nodes, elements, panels, pattern, props,
                                lateral_loads, bt)
            def_mm = get_deformation(model, target_node)
            cumple = def_mm <= max_def
            paneles_braced = ", ".join(str(i + 1) for i, b in enumerate(pattern) if b)
            rows.append({
                "Config": idx + 1,
                "Tipo": bt,
                "Riostras": k,
                "Paneles": paneles_braced if paneles_braced else "—",
                "Deformacion (mm)": round(def_mm, 4),
                "Max Permitido (mm)": max_def,
                "Cumple": cumple,
            })
        except Exception:
            rows.append({
                "Config": idx + 1,
                "Tipo": bt,
                "Riostras": k,
                "Paneles": "ERROR",
                "Deformacion (mm)": float("nan"),
                "Max Permitido (mm)": max_def,
                "Cumple": False,
            })

        pct = (idx + 1) / total
        progress_bar.progress(pct, text=f"Analizando {idx + 1} de {total}...")

    progress_bar.empty()
    elapsed = time.time() - start_time

    df = pd.DataFrame(rows)
    df_passing = df[df["Cumple"] == True].sort_values("Deformacion (mm)").reset_index(drop=True)
    df_failing = df[df["Cumple"] == False].sort_values("Deformacion (mm)", ascending=False).reset_index(drop=True)

    st.session_state.results = {
        "df": df,
        "df_passing": df_passing,
        "df_failing": df_failing,
        "total": len(rows),
        "passed": len(df_passing),
        "elapsed": elapsed,
        "target_node": target_node,
        "max_def": max_def,
    }
    st.session_state.analysis_run = True
    st.rerun()

if st.session_state.analysis_run and st.session_state.results:
    r = st.session_state.results
    df = r["df"]

    st.subheader("Resumen")
    mc = st.columns(4)
    mc[0].metric("Combinaciones evaluadas", r["total"])
    mc[1].metric("Cumplen criterio", r["passed"],
                 delta=f"{r['passed'] / max(r['total'], 1) * 100:.1f}%")
    mc[2].metric("No cumplen", r["total"] - r["passed"])
    mc[3].metric("Tiempo", f"{r['elapsed']:.1f} s")

    st.divider()

    tab_lista, tab_mejor, tab_peor, tab_graf = st.tabs([
        "Todas", "Mejor", "Peor", "Gráfica"])

    _COLS = ["Config", "Tipo", "Riostras", "Deformacion (mm)", "Max Permitido (mm)", "Cumple"]

    def _display(df):
        cols = _COLS[:]
        if "Paneles" in df.columns:
            cols.insert(3, "Paneles")
        d = df[cols].copy()
        d["Cumple"] = d["Cumple"].map({True: "✅", False: "❌"})
        return d

    with tab_lista:
        st.dataframe(_display(r["df"]), use_container_width=True, hide_index=True)

    def _show_config(row, label):
        st.markdown(f"**{label}**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Deformación", f"{row['Deformacion (mm)']:.2f} mm")
        c2.metric("Riostras", int(row["Riostras"]))
        c3.metric("Tipo", row["Tipo"])
        st.markdown(f"**Paneles arriostrados:** {row['Paneles']}")
        nodes, elements, panels = st.session_state.frame_info
        if "Paneles" in row:
            ps = row["Paneles"]
            indices = [int(x.strip()) - 1 for x in ps.split(",")] if ps and ps != "—" else []
        else:
            indices = [i for i, c in enumerate(row.get("Patron", "")) if c == "X"]
        pattern = [i in indices for i in range(total_panels)]
        actual_bt = row.get("Tipo", brace_type)
        loads = st.session_state.get("lateral_loads", [])
        fig = plot_frame(nodes, elements, panels, pattern,
                         props["stories"], props["bays"],
                         {**props, "brace_type": actual_bt},
                         loads=loads)
        st.pyplot(fig)
        plt.close(fig)

    with tab_mejor:
        if len(r["df_passing"]) > 0:
            best = r["df_passing"].iloc[0]
            _show_config(best, "Mejor configuración (menor deformación)")
        else:
            st.error("Ninguna configuración cumple el criterio.")

    with tab_peor:
        if len(r["df_failing"]) > 0:
            worst = r["df_failing"].iloc[0]
            _show_config(worst, "Peor configuración (mayor deformación)")
        else:
            st.success("Todas las configuraciones cumplen el criterio.")

    with tab_graf:
        fig = plot_comparison(r["df"])
        st.pyplot(fig)
        plt.close(fig)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        st.download_button("Descargar gráfica PNG", buf, "comparacion_riostras.png",
                           mime="image/png", use_container_width=True)

        # CSV
        csv = df.to_csv(index=False)
        st.download_button("Descargar resultados CSV", csv,
                           "resultados_riostras.csv", mime="text/csv",
                           use_container_width=True)

elif st.session_state.get("analysis_init"):
    pass
elif not st.session_state.analysis_run:
    st.info("Configura el pórtico en el panel lateral y presiona **Ejecutar Análisis**.")

st.divider()
st.caption("Optimización de Riostras con PyNite | Evaluación combinatoria de configuraciones de arriostramiento")
