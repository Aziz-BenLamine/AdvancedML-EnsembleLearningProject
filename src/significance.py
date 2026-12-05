"""Check whether model-score differences repeat across datasets."""

import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


def compare_models(results, metric="test_f1", reference="stacking"):
    """Run an overall Friedman test, then paired Wilcoxon tests.

    Scores are paired by dataset. Pairwise p-values are not adjusted for
    multiple comparisons.
    """
    scores = results.pivot_table(
        index="dataset", columns="model", values=metric, aggfunc="first"
    ).dropna()
    other_models = [model for model in scores.columns if model != reference]
    if reference not in scores.columns or len(other_models) < 2 or len(scores) < 2:
        return {"error": "need three models and two complete datasets"}

    statistic, pvalue = friedmanchisquare(*[scores[model] for model in scores.columns])
    rows = []
    for other_model in other_models:
        try:
            stat, p = wilcoxon(
                scores[reference],
                scores[other_model],
                zero_method="wilcox",
                alternative="two-sided",
            )
        except ValueError:
            stat, p = float("nan"), 1.0
        rows.append(
            {
                "reference": reference,
                "other": other_model,
                "statistic": stat,
                "p_value": p,
            }
        )
    return {
        "friedman_statistic": statistic,
        "friedman_p_value": pvalue,
        "wilcoxon": pd.DataFrame(rows),
    }
