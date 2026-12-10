"""Decision Support System - calculation module.

Used by app.py:
    DEFAULT_PROBLEM_DATA, calculate_decision_matrix,
    calculate_decision_tree, compare_techniques
"""

import pandas as pd

DEFAULT_PROBLEM_DATA = {
    "company_name": "Superstore",
    "problem_title": "Which growth option should we invest in?",
    "matrix_alternatives": ["Expand Product Line", "Open New Store", "Launch Online Store"],
    "criteria_weights": {
        "Profit Potential": 0.35,
        "Customer Demand": 0.25,
        "Implementation Time": 0.15,
        "Risk": 0.25,
    },
    "criteria_types": {
        "Profit Potential": "benefit",
        "Customer Demand": "benefit",
        "Implementation Time": "cost",
        "Risk": "cost",
    },
    "criteria_scores": {
        "Profit Potential": [7, 9, 8],
        "Customer Demand": [8, 7, 9],
        "Implementation Time": [3, 8, 5],
        "Risk": [3, 7, 4],
    },
    "tree_costs": [50000, 120000, 40000],
    "tree_high_returns": [150000, 300000, 110000],
    "tree_low_returns": [60000, 80000, 30000],
    "prob_high_demand": 0.6,
}


def _add_rank(df, col):
    """Sort descending by `col` and add a Rank column (ties share a rank)."""
    df = df.sort_values(col, ascending=False, kind="stable").reset_index(drop=True)
    df["Rank"] = df[col].rank(method="min", ascending=False).astype(int)
    return df


# ------------------------------------------------------------ Decision Matrix
def calculate_decision_matrix(alternatives, criteria_scores, criteria_weights, criteria_types):
    if not criteria_scores:
        raise ValueError("أضيفي خاصية (Criterion) واحدة على الأقل في الـ Decision Matrix.")

    total_weight = sum(criteria_weights.values())
    if total_weight <= 0:
        raise ValueError("مجموع الأوزان لازم يكون أكبر من صفر.")

    totals = {a: 0.0 for a in alternatives}
    for crit, values in criteria_scores.items():
        if len(values) != len(alternatives):
            raise ValueError(f"عدد الدرجات للخاصية '{crit}' لا يساوي عدد البدائل.")
        w = criteria_weights[crit] / total_weight  # normalize weights to sum to 1
        best, worst = max(values), min(values)
        for a, v in zip(alternatives, values):
            if best == worst:
                norm = 1.0
            elif criteria_types.get(crit, "benefit") == "cost":
                norm = (best - v) / (best - worst)  # lower is better
            else:
                norm = (v - worst) / (best - worst)  # higher is better
            totals[a] += w * norm

    df = pd.DataFrame({"Alternative": alternatives, "Total Score": [round(totals[a], 4) for a in alternatives]})
    df = _add_rank(df, "Total Score")
    best_alt = df.loc[0, "Alternative"]
    best_score = float(df.loc[0, "Total Score"])
    return {
        "results_df": df,
        "best_alternative": best_alt,
        "best_score": best_score,
        "explanation": (
            f"'{best_alt}' has the highest weighted score ({best_score:g}). "
            "Each criterion is scaled from 0 to 1 (inverted for 'cost' criteria), "
            "multiplied by its weight, and summed."
        ),
    }


# ------------------------------------------------------------- Decision Tree
def calculate_decision_tree(alternatives, costs, high_demand_returns, low_demand_returns, prob_high_demand):
    if not 0.0 <= prob_high_demand <= 1.0:
        raise ValueError("الاحتمال لازم يكون بين 0 و 1.")
    n = len(alternatives)
    if not (len(costs) == len(high_demand_returns) == len(low_demand_returns) == n):
        raise ValueError("بيانات التكلفة والعوائد لازم تكون لكل البدائل.")

    p_low = 1.0 - prob_high_demand
    expected = [prob_high_demand * h + p_low * l for h, l in zip(high_demand_returns, low_demand_returns)]
    net = [round(e - c, 4) for e, c in zip(expected, costs)]

    df = pd.DataFrame(
        {
            "Alternative": alternatives,
            "Cost": costs,
            "Expected Return": [round(e, 4) for e in expected],
            "Net EV": net,
        }
    )
    df = _add_rank(df, "Net EV")
    best_alt = df.loc[0, "Alternative"]
    best_net = float(df.loc[0, "Net EV"])
    return {
        "results_df": df,
        "best_alternative": best_alt,
        "best_net_ev": best_net,
        "explanation": (
            f"'{best_alt}' has the highest Net EV ({best_net:g}). "
            "Expected Return = p(high) × high return + p(low) × low return, "
            "and Net EV = Expected Return − Cost."
        ),
    }


# ---------------------------------------------------------------- Comparison
def compare_techniques(matrix_res, tree_res):
    m_df = matrix_res["results_df"].set_index("Alternative")
    t_df = tree_res["results_df"]

    rows = []
    for alt in t_df["Alternative"]:
        rows.append(
            {
                "Alternative": alt,
                "Decision Matrix Rank": int(m_df.loc[alt, "Rank"]) if alt in m_df.index else "N/A",
                "Decision Tree Rank": int(t_df.loc[t_df["Alternative"] == alt, "Rank"].iloc[0]),
            }
        )
    comparison_df = pd.DataFrame(rows)

    m_best = matrix_res["best_alternative"]
    t_best = tree_res["best_alternative"]
    agreed = m_best == t_best
    if agreed:
        text = f"Both techniques recommend '{m_best}'. This is a strong, consistent choice."
    else:
        text = (
            f"The Decision Matrix suggests '{m_best}', while the Decision Tree suggests '{t_best}'. "
            "Consider which factors matter more: qualitative criteria or expected financial value."
        )
    return {
        "agreed": agreed,
        "matrix_best": m_best,
        "tree_best": t_best,
        "comparison_df": comparison_df,
        "comparison_explanation": text,
    }
