"""Layer 1c: tables and charts for any square matrix (covariance, shared minutes, with/without effects)."""
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list
from scipy.spatial.distance import squareform


def similarity_order(corr):
    """Order assets so those that rise and fall together sit next to each other."""
    dist = 1 - corr.values                  # 0 = identical, 1 = unrelated, 2 = opposite
    np.fill_diagonal(dist, 0)
    d = squareform(dist, checks=False)      # the list-of-pairs form scipy expects
    tree = optimal_leaf_ordering(linkage(d, method="average"), d)
    return corr.index[leaves_list(tree)].tolist()


def pair_table(matrix, order, fmt="{:.0f}", cmap="Blues", diverging=False, triangle=True, mark=None):
    """Styled table: each pair once (triangle=True) or the full square, diagonal black, optional outlined cells."""
    m = matrix.loc[order, order]
    keep = np.tril(np.ones(m.shape, bool), k=-1) if triangle else ~np.eye(len(m), dtype=bool)
    shown = m.where(keep)
    lim = np.nanmax(np.abs(shown.values))
    low = -lim if diverging else 0
    flag = mark.loc[order, order].values if mark is not None else np.zeros(m.shape, bool)

    def paint(_):
        css = pd.DataFrame(np.where(keep, "", "background-color:transparent"), index=m.index, columns=m.columns)
        css = css.mask(keep & flag, "font-weight:bold;border:3px solid black")
        for p in m.index:
            css.loc[p, p] = "background-color:black"
        return css

    return (shown.style.background_gradient(cmap=cmap, vmin=low, vmax=lim)
            .apply(paint, axis=None).format(fmt, na_rep=""))


def chemistry_map(effects, mark, order, title, note, fname, split=5, fmt="{:+.1f}"):
    """Annotated heatmap: rows = asset affected, columns = asset present. Outlined cells have intervals excluding zero."""
    m = effects.loc[order, order].values.astype(float)
    flag = mark.loc[order, order].values
    n, lim = len(order), np.nanmax(np.abs(effects.values))
    cmap = copy.copy(plt.get_cmap("RdBu")); cmap.set_bad("#2b2b2b")
    first = [p.split()[0] for p in order]
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=-lim, vmax=lim)
    for i in range(n):
        for j in range(n):
            if np.isnan(m[i, j]):
                continue
            ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=10,
                    fontweight="bold" if flag[i, j] else "normal",
                    color="white" if abs(m[i, j]) > 0.6 * lim else "black")
            if flag[i, j]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=2.5))
    ax.axhline(split - 0.5, color="black", lw=3); ax.axvline(split - 0.5, color="black", lw=3)
    ax.set_xticks(range(n)); ax.set_xticklabels(first, fontsize=11)
    ax.set_yticks(range(n)); ax.set_yticklabels(first, fontsize=11)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.set_xlabel("Teammate on the floor", fontsize=12, labelpad=10)
    ax.set_ylabel("Player affected", fontsize=12, labelpad=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.04)
    cb.set_label("Change in Game Score per 36 minutes when the teammate is on the floor", fontsize=10)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, note, ha="center", fontsize=8.5, color="#444444")
    plt.savefig(fname, dpi=200, bbox_inches="tight")
    plt.show()
