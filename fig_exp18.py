# -*- coding: utf-8 -*-
"""Figure for exp18 (three-dimensional terrain); shared by the experiment and by
a stand-alone regeneration from ``exp18_3d_terrain.json``."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_figure(out, path, dpi=180):
    cfg = out["config"]
    H0 = cfg["terrain"]["h0_m"]; X0 = cfg["terrain"]["x0_m"]
    LX = cfg["terrain"]["Lx_m"]; LY = cfg["terrain"]["Ly_m"]
    S = np.tan(np.deg2rad(cfg["terrain"]["oblique_deg"]))
    RMAX = cfg["range_m"]; DY = cfg["dy"]
    NY = cfg["Ny"]; ZMAX = cfg["Zmax"]
    Z = np.arange(cfg["Nz"]) * cfg["dz"]
    Y = (np.arange(NY) - NY // 2) * DY

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9),
                                   gridspec_kw={"width_ratios": [1.18, 1.0]})
    # ---- (a) terrain height map, zoomed on the ridge -------------------
    xg = np.linspace(3.0e3, 9.0e3, 241)
    yg = np.linspace(-160.0, 160.0, 161)
    XG, YG = np.meshgrid(xg, yg, indexing="ij")
    HG = H0 * np.exp(-((XG - X0 - S * YG) / LX) ** 2 - (YG / LY) ** 2)
    lv = np.linspace(0.0, H0, 16)
    cf = ax1.contourf(XG / 1e3, YG, HG, levels=lv, cmap="terrain")
    ax1.contour(XG / 1e3, YG, HG, levels=[0.5 * H0], colors="k",
                linewidths=0.9, linestyles="--")
    ax1.text(6.15, 118, "crest line, $25^\\circ$", fontsize=7, color="k")
    ax1.annotate("antenna at 0 km\n(left of this window)", (3.02, 0.0),
                 xytext=(3.1, -142), fontsize=7,
                 arrowprops=dict(arrowstyle="->", lw=0.7))
    ax1.set_xlim(3.0, 9.0)
    ax1.set_ylim(-160, 160)
    ax1.set_xlabel("Range (km)")
    ax1.set_ylabel("Cross-range $y$ (m)")
    ax1.set_title("(a) oblique ridge, $z_{s0}=150$ m")
    cb = fig.colorbar(cf, ax=ax1, pad=0.02)
    cb.set_label("terrain height (m)", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # ---- (b) loss against height at 12 km ------------------------------
    styles = (("tall", "k-", "tall domain, $Z_{\\max}=800$ m"),
              ("cab", "C2-", "CAB $m=4$, $Z_{\\max}=400$ m"),
              ("cap20", "C1--", "20-row cap, $Z_{\\max}=400$ m"))
    for tag, ls, lab in styles:
        ax2.plot(Z, np.asarray(out["runs"][tag]["db_z_0_400"]), ls, lw=1.3,
                 label=lab)
    ax2.axvline(H0, color="0.4", lw=0.8, ls=":")
    ax2.text(H0 + 6, -57, "crest height", fontsize=7, color="0.35")
    ax2.set_xlim(0, ZMAX)
    ax2.set_ylim(-60, 2)
    ax2.set_xlabel("Height $z$ (m)")
    ax2.set_ylabel("loss (dB, rel. tall-domain peak)")
    ax2.set_title("(b) cross-range-averaged loss at 12 km")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
