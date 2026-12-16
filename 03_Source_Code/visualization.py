"""Small plotting helpers reused by the notebooks."""
import matplotlib.pyplot as plt
import seaborn as sns

VIZ_DIR = "../04_Visualizations/"


def hist_with_mean_median(series, title, ax=None):
    ax = ax or plt.gca()
    sns.histplot(series, bins=50, kde=True, ax=ax, color="#2a6f97")
    ax.axvline(series.mean(), color="red", ls="--", label="mean %.1f" % series.mean())
    ax.axvline(series.median(), color="green", ls="-", label="median %.1f" % series.median())
    ax.set_title(title)
    ax.legend()
    return ax


def save(fig_name, dpi=150):
    plt.tight_layout()
    plt.savefig(VIZ_DIR + fig_name, dpi=dpi)


def correlation_heatmap(df, cols, fig_name="correlation_heatmap.png"):
    plt.figure(figsize=(11, 9))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Correlation heatmap")
    save(fig_name)
