import html

import pandas as pd
import streamlit as st

from DSS2 import (
    DEFAULT_PROBLEM_DATA,
    calculate_decision_matrix,
    calculate_decision_tree,
    compare_techniques,
)

st.set_page_config(page_title="Decision Support System", page_icon="🎯", layout="wide")

D = DEFAULT_PROBLEM_DATA
DEFAULT_ALTS = list(D["matrix_alternatives"])
DO_NOTHING = "Do Nothing"  # evaluated in the Decision Tree only
DEFAULT_ROOT_LABEL = "Decision"  # default text of the first box in the tree diagram
RESERVED_NAMES = {"criterion", "type", "weight"}

st.markdown(
    """
<style>
.hero {text-align:center; padding:1.2rem 0 0.4rem;}
.hero h1 {margin-bottom:0.2rem;}
.hero p {opacity:.7; margin:0;}
.step-badge {display:inline-block; background:#6C5CE7; color:#fff; border-radius:8px;
             padding:2px 11px; font-weight:700; margin-right:10px;}
.step-title {font-size:1.25rem; font-weight:700;}
.best-card {border-radius:16px; padding:1.1rem 1.4rem;
            background:linear-gradient(135deg, rgba(108,92,231,.20), rgba(0,184,148,.20));
            border:1px solid rgba(108,92,231,.40); margin-bottom:.6rem;}
.best-card .label {font-size:.72rem; letter-spacing:.08em; opacity:.75; font-weight:600;}
.best-card .name {font-size:1.7rem; font-weight:800; margin:.15rem 0;}
.best-card .note {opacity:.8;}
</style>
<div class="hero">
  <h1>🎯 Make the Best Decision in Minutes</h1>
  <p>Define the problem, enter your data, apply the decision technique(s) you choose, and compare the results.</p>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- helpers
def default_at(values, i):
    return values[i] if i < len(values) else 0.0


def step_header(letter, title, subtitle=""):
    st.markdown(
        f'<span class="step-badge">{letter}</span><span class="step-title">{title}</span>',
        unsafe_allow_html=True,
    )
    if subtitle:
        st.caption(subtitle)


def best_card(label, name, note=""):
    return (
        f'<div class="best-card"><div class="label">{html.escape(label)}</div>'
        f'<div class="name">🏆 {html.escape(str(name))}</div>'
        f'<div class="note">{html.escape(note)}</div></div>'
    )


def build_matrix_inputs(df, alternatives):
    scores, weights, types = {}, {}, {}
    for _, row in df.iterrows():
        name = "" if pd.isna(row["Criterion"]) else str(row["Criterion"]).strip()
        if not name:
            continue
        if name in scores:
            raise ValueError(f"اسم الخاصية '{name}' مكرر.")
        types[name] = row["Type"] if pd.notna(row["Type"]) else "benefit"
        weights[name] = float(row["Weight"]) if pd.notna(row["Weight"]) else 0.0
        scores[name] = [float(row[a]) if pd.notna(row[a]) else 0.0 for a in alternatives]
    return scores, weights, types


def build_tree_inputs(df):
    df = df.fillna(0.0)
    return (
        df["Cost"].astype(float).tolist(),
        df["High Return"].astype(float).tolist(),
        df["Low Return"].astype(float).tolist(),
    )


def render_ranking(df, score_col, title):
    st.markdown(f"**{title}**")
    values = df[score_col].astype(float)
    lo, hi = values.min(), values.max()
    for _, row in df.iterrows():
        s = float(row[score_col])
        frac = 1.0 if hi == lo else min(1.0, 0.05 + 0.95 * (s - lo) / (hi - lo))
        st.progress(frac, text=f"#{int(row['Rank'])}  {row['Alternative']}  —  {s:g}")


def esc(text):
    return str(text).replace('"', "'").replace("\\", "/")


def build_tree_dot(alts, costs, highs, lows, p_high, best, root_label):
    p_low = round(1.0 - p_high, 6)
    lines = [
        "digraph G {",
        '  graph [rankdir=LR, bgcolor="white", nodesep=0.35, ranksep=1.0];',
        '  node [fontname="Helvetica", fontsize=11, style=filled, fontcolor="black", color="#555555"];',
        '  edge [fontname="Helvetica", fontsize=10, fontcolor="black", color="#555555"];',
        f'  D [label="{esc(root_label)}", shape=square, fillcolor="#FFE08A"];',
    ]
    for i, name in enumerate(alts):
        net = p_high * highs[i] + p_low * lows[i] - costs[i]
        fill = "#B7F0C1" if name == best else "#DCD6FF"
        lines.append(f'  A{i} [label="{esc(name)}\\nNet EV = {net:g}", shape=ellipse, fillcolor="{fill}"];')
        lines.append(f'  D -> A{i} [label="cost {costs[i]:g}"];')
        lines.append(f'  H{i} [label="High demand\\nreturn {highs[i]:g}", shape=box, fillcolor="#FFFFFF"];')
        lines.append(f'  L{i} [label="Low demand\\nreturn {lows[i]:g}", shape=box, fillcolor="#FFFFFF"];')
        lines.append(f'  A{i} -> H{i} [label="p = {p_high:g}"];')
        lines.append(f'  A{i} -> L{i} [label="p = {p_low:g}"];')
    lines.append("}")
    return "\n".join(lines)


def matrix_inputs(alts):
    st.caption(
        "Each row is a criterion (e.g. Price, Quality, Time, Risk). Weight = importance. "
        "Type: 'benefit' = higher is better, 'cost' = lower is better (use it for Risk or Cost). "
        "Add or delete rows as you need."
    )
    rows = []
    for crit in D["criteria_weights"]:
        row = {"Criterion": crit, "Type": D["criteria_types"][crit], "Weight": D["criteria_weights"][crit]}
        defaults = D["criteria_scores"][crit]
        for i, a in enumerate(alts):
            row[a] = default_at(defaults, i)
        rows.append(row)
    return st.data_editor(
        pd.DataFrame(rows),
        num_rows="dynamic",
        key="matrix_" + "|".join(alts),
        column_config={
            "Type": st.column_config.SelectboxColumn("Type", options=["benefit", "cost"], required=True),
            "Weight": st.column_config.NumberColumn("Weight", min_value=0.0),
        },
    )


def tree_inputs(alts):
    st.caption("For each alternative: its cost and the expected return if demand is high or low.")

    root_label = st.text_input(
        "Label of the first box in the tree diagram",
        value=DEFAULT_ROOT_LABEL,
        key="tree_root_label",
        help="This is the yellow box at the start of the tree. Type your own question or title if you like.",
    )
    root_label = root_label.strip() or DEFAULT_ROOT_LABEL

    name_taken = DO_NOTHING.lower() in {a.lower() for a in alts}
    include_do_nothing = st.checkbox(
        f"Add the '{DO_NOTHING}' option (Decision Tree only)",
        value=True,
        disabled=name_taken,
        help="This option is evaluated in the Decision Tree only. It is not part of the Decision Matrix.",
    )
    add_do_nothing = include_do_nothing and not name_taken
    tree_alts = alts + [DO_NOTHING] if add_do_nothing else list(alts)

    tree_rows = []
    for i, a in enumerate(tree_alts):
        is_extra = add_do_nothing and i == len(alts)
        tree_rows.append(
            {
                "Alternative": a,
                "Cost": 0.0 if is_extra else default_at(D["tree_costs"], i),
                "High Return": 0.0 if is_extra else default_at(D["tree_high_returns"], i),
                "Low Return": 0.0 if is_extra else default_at(D["tree_low_returns"], i),
            }
        )
    tree_df = st.data_editor(
        pd.DataFrame(tree_rows),
        key="tree_" + "|".join(tree_alts),
        disabled=["Alternative"],
        hide_index=True,
    )
    prob_high = st.slider("Probability of high demand", 0.0, 1.0, float(D["prob_high_demand"]), 0.05)
    st.caption(f"Probability of low demand = {1 - prob_high:.2f}")
    return tree_alts, tree_df, prob_high, root_label


# ------------------------------------------------------ A. Problem Definition
with st.container(border=True):
    step_header("A", "Problem Definition", "Who is deciding, what is the problem, and what are the options?")
    c1, c2 = st.columns(2)
    company_name = c1.text_input("Company / Organization", D["company_name"])
    problem_title = c2.text_input("Problem to solve", D["problem_title"])

    n_alts = int(
        st.number_input("Number of alternatives", min_value=2, max_value=8, value=len(DEFAULT_ALTS), step=1)
    )
    name_cols = st.columns(min(n_alts, 4))
    alts = []
    for i in range(n_alts):
        default_name = DEFAULT_ALTS[i] if i < len(DEFAULT_ALTS) else f"Alternative {i + 1}"
        alts.append(name_cols[i % len(name_cols)].text_input(f"Alternative {i + 1}", default_name, key=f"alt_{i}").strip())

if any(a == "" for a in alts):
    st.error("Every alternative needs a name.")
    st.stop()
if len({a.lower() for a in alts}) != len(alts):
    st.error("Alternative names must not be duplicated.")
    st.stop()
if any(a.lower() in RESERVED_NAMES for a in alts):
    st.error("Alternative names cannot be 'Criterion', 'Type' or 'Weight'.")
    st.stop()

# Containers are created in display order (B, then C) but filled C first,
# because the technique checkboxes in C decide what B shows.
cont_b = st.container(border=True)
cont_c = st.container(border=True)

# ------------------------------------------------ C. Apply Decision Techniques
with cont_c:
    step_header(
        "C",
        "Apply Decision Techniques",
        "Choose how to solve the problem: Decision Matrix, Decision Tree, or both (to compare them).",
    )
    t1, t2 = st.columns(2)
    use_matrix = t1.checkbox("Decision Matrix", value=True)
    t1.caption(
        "Scores each alternative against weighted criteria (benefit / cost) "
        "and ranks them by total weighted score."
    )
    use_tree = t2.checkbox("Decision Tree", value=True)
    t2.caption(
        "Uses probabilities, costs and returns to compute the Expected Return "
        "and Net EV (expected return − cost) of each alternative."
    )
    if not (use_matrix or use_tree):
        st.warning("Select at least one technique.")
    calculate = st.button("Calculate", type="primary", disabled=not (use_matrix or use_tree))

# ------------------------------------------------------------ B. Data Input
matrix_df = tree_df = prob_high = None
tree_alts = []
root_label = DEFAULT_ROOT_LABEL

with cont_b:
    step_header("B", "Data Input", "Enter the data for the technique(s) you selected in Part C. You can change any number and press Calculate again.")
    labels = []
    if use_matrix:
        labels.append("Criteria & scores (Decision Matrix)")
    if use_tree:
        labels.append("Costs, returns & probability (Decision Tree)")

    if not labels:
        st.info("Tick at least one technique in Part C to enter its data.")
    else:
        tabs = st.tabs(labels)
        pos = 0
        if use_matrix:
            with tabs[pos]:
                matrix_df = matrix_inputs(alts)
            pos += 1
        if use_tree:
            with tabs[pos]:
                tree_alts, tree_df, prob_high, root_label = tree_inputs(alts)

current_sig = repr(
    (
        company_name,
        problem_title,
        alts,
        use_matrix,
        use_tree,
        matrix_df.to_dict("records") if matrix_df is not None else None,
        tree_alts,
        tree_df.to_dict("records") if tree_df is not None else None,
        prob_high,
        root_label,
    )
)

# ---------------------------------------------------------------- calculate
if calculate:
    try:
        matrix_res = tree_res = comparison = None
        tree_data = None
        if use_matrix:
            scores, weights, types = build_matrix_inputs(matrix_df, alts)
            matrix_res = calculate_decision_matrix(
                alternatives=alts,
                criteria_scores=scores,
                criteria_weights=weights,
                criteria_types=types,
            )
        if use_tree:
            costs, highs, lows = build_tree_inputs(tree_df)
            tree_res = calculate_decision_tree(
                alternatives=tree_alts,
                costs=costs,
                high_demand_returns=highs,
                low_demand_returns=lows,
                prob_high_demand=prob_high,
            )
            tree_data = (list(tree_alts), costs, highs, lows, prob_high, root_label)
        if matrix_res is not None and tree_res is not None:
            comparison = compare_techniques(matrix_res, tree_res)
    except ValueError as err:
        st.error(str(err))
    else:
        st.session_state["dss"] = {
            "company": company_name.strip() or D["company_name"],
            "problem": problem_title.strip() or D["problem_title"],
            "matrix": matrix_res,
            "tree": tree_res,
            "comparison": comparison,
            "tree_inputs": tree_data,
            "sig": current_sig,
        }

# ------------------------------------------------ D. Results & Recommendation
state = st.session_state.get("dss")
if state:
    m_res, t_res, cmp_res = state["matrix"], state["tree"], state["comparison"]

    with st.container(border=True):
        step_header("D", "Results & Recommendation")
        if state["sig"] != current_sig:
            st.warning("You changed the inputs or the techniques. Press Calculate to refresh the results.")

        st.markdown(f"### {state['company']}")
        st.caption(state["problem"])

        # --- recommended decision
        if cmp_res is not None and cmp_res["agreed"]:
            st.markdown(
                best_card("RECOMMENDED DECISION", cmp_res["matrix_best"], "Both techniques agree on this alternative."),
                unsafe_allow_html=True,
            )
        elif cmp_res is not None:
            b1, b2 = st.columns(2)
            b1.markdown(
                best_card("DECISION MATRIX SUGGESTS", cmp_res["matrix_best"], f"Total score {m_res['best_score']:g}"),
                unsafe_allow_html=True,
            )
            b2.markdown(
                best_card("DECISION TREE SUGGESTS", cmp_res["tree_best"], f"Net EV {t_res['best_net_ev']:g}"),
                unsafe_allow_html=True,
            )
        elif m_res is not None:
            st.markdown(
                best_card("RECOMMENDED DECISION", m_res["best_alternative"], f"Based on the Decision Matrix · total score {m_res['best_score']:g}"),
                unsafe_allow_html=True,
            )
        elif t_res is not None:
            st.markdown(
                best_card("RECOMMENDED DECISION", t_res["best_alternative"], f"Based on the Decision Tree · Net EV {t_res['best_net_ev']:g}"),
                unsafe_allow_html=True,
            )

        # --- ranking
        st.markdown("#### Ranking of alternatives")
        rank_cols = st.columns(int(m_res is not None) + int(t_res is not None))
        k = 0
        if m_res is not None:
            with rank_cols[k]:
                render_ranking(m_res["results_df"], "Total Score", "Decision Matrix")
            k += 1
        if t_res is not None:
            with rank_cols[k]:
                render_ranking(t_res["results_df"], "Net EV", "Decision Tree")

        # --- details
        tab_labels = []
        if m_res is not None:
            tab_labels.append("Decision Matrix")
        if t_res is not None:
            tab_labels.append("Decision Tree")
        if cmp_res is not None:
            tab_labels.append("Comparison")
        res_tabs = st.tabs(tab_labels)
        pos = 0

        if m_res is not None:
            with res_tabs[pos]:
                st.dataframe(m_res["results_df"], hide_index=True)
                st.bar_chart(m_res["results_df"].set_index("Alternative")["Total Score"])
                st.info(m_res["explanation"])
            pos += 1

        if t_res is not None:
            with res_tabs[pos]:
                st.dataframe(t_res["results_df"], hide_index=True)
                st.bar_chart(t_res["results_df"].set_index("Alternative")[["Expected Return", "Net EV"]])
                st.markdown("**Decision tree diagram**")
                t_alts, t_costs, t_highs, t_lows, t_p, t_root = state["tree_inputs"]
                st.graphviz_chart(
                    build_tree_dot(t_alts, t_costs, t_highs, t_lows, t_p, t_res["best_alternative"], t_root)
                )
                st.info(t_res["explanation"])
            pos += 1

        if cmp_res is not None:
            with res_tabs[pos]:
                st.dataframe(cmp_res["comparison_df"].astype(str), hide_index=True)
                matrix_names = set(m_res["results_df"]["Alternative"])
                only_tree = [a for a in state["tree_inputs"][0] if a not in matrix_names]
                if only_tree:
                    st.caption(
                        f"{', '.join(only_tree)}: evaluated in the Decision Tree only, "
                        "so it has no Decision Matrix rank."
                    )
                if cmp_res["agreed"]:
                    st.success(cmp_res["comparison_explanation"])
                else:
                    st.warning(cmp_res["comparison_explanation"])
                    st.caption(
                        "الاختلاف طبيعي: الـ Decision Matrix بتعتمد على أوزان ودرجات المعايير، "
                        "أما الـ Decision Tree فبتعتمد على الاحتمالات والعوائد والتكلفة (القيمة المتوقعة)."
                    )
