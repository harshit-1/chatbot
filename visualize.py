"""
visualize.py
------------
Turns raw SQL result rows into something chartable. This step is
deliberately NOT an LLM call — it's a mechanical mapping based on the
shape of the result set, which is realistic: visualization type usually
follows directly from "one categorical column + one numeric column" =
bar chart, and with a fixed set of 5 supported question types, the shapes
of the results are predictable enough not to need a model deciding this.
"""

import pandas as pd


def rows_to_chart_df(rows: list[dict]) -> pd.DataFrame | None:
    if not rows:
        return None
    df = pd.DataFrame(rows)
    if df.shape[1] < 2:
        return None
    label_col = df.columns[0]
    value_col = df.columns[1]
    df = df[[label_col, value_col]].set_index(label_col)
    return df
