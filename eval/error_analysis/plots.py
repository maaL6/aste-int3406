"""Biểu đồ (matplotlib, ảnh PNG để chèn vào báo cáo/slide)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from classify import ALL  # noqa: E402

# Bảng màu phân loại đã kiểm định (thứ tự cố định). Màu đi theo MÔ HÌNH, không theo thứ hạng.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
KNOWN_MODELS = ["spanaste", "emcgcn", "mvp", "gtsbert", "gtsbilstm", "crf", "rule"]  # tên ở quy ước mục 1, bỏ dấu gạch
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def model_color(name: str, all_names=None) -> str:
    key = name.lower().replace("-", "").replace("_", "")
    if key in KNOWN_MODELS:
        return SERIES[KNOWN_MODELS.index(key)]
    others = sorted(n for n in (all_names or [name])
                    if n.lower().replace("-", "").replace("_", "") not in KNOWN_MODELS)
    i = len(KNOWN_MODELS) + (others.index(name) if name in others else 0)
    return SERIES[i % len(SERIES)]


def _style(ax, axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def compare_errors(err: pd.DataFrame, dataset: str, path):
    """err: các cột model, loai_loi, so_luong (trung bình theo seed)."""
    models = list(dict.fromkeys(err["model"]))
    cats = ALL
    k = len(models)
    h = 0.8 / k
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.32 * len(cats) * max(1.0, 0.6 * k)), dpi=150)
    for i, mname in enumerate(models):
        d = err[err["model"] == mname].set_index("loai_loi").reindex(cats)["so_luong"].fillna(0)
        ys = [len(cats) - 1 - j + ((k - 1) / 2 - i) * h for j in range(len(cats))]
        ax.barh(ys, d.values, height=h * 0.9, color=model_color(mname, models), label=mname)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(list(reversed(cats)))
    _style(ax)
    ax.set_xlabel("Số lỗi (trung bình các seed)", color=TEXT2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=k)
    ax.set_title(f"Loại lỗi theo mô hình — {dataset}", loc="left", fontsize=11, color=TEXT, pad=26)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def compare_breakdown(bd: pd.DataFrame, dataset: str, path, dims=None):
    """bd: các cột model, nhom, muc, f1 (trung bình theo seed)."""
    dims = dims or list(dict.fromkeys(bd["nhom"]))
    models = list(dict.fromkeys(bd["model"]))
    cols = 2
    rows = (len(dims) + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.4 * rows), dpi=150, squeeze=False)
    k = len(models)
    w = 0.8 / k
    for ax, dim in zip(axes.flat, dims):
        d = bd[bd["nhom"] == dim]
        groups = list(dict.fromkeys(d["muc"]))
        for i, mname in enumerate(models):
            v = d[d["model"] == mname].set_index("muc").reindex(groups)["f1"]
            xs = [j - 0.4 + w / 2 + i * w for j in range(len(groups))]
            ax.bar(xs, v.values, width=w * 0.9, color=model_color(mname, models), label=mname)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups)
        ax.set_ylim(0, 100)
        ax.set_title(dim, loc="left", fontsize=10, color=TEXT)
        _style(ax, axis="y")
    for ax in list(axes.flat)[len(dims):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper right", ncol=k)
    fig.suptitle(f"F1 theo nhóm — {dataset}", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)
