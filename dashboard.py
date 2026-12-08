# Desktop dashboard for the merger arbitrage results.
# Reads data/deals.csv, data/predictions_test.csv and results/ (run the pipeline first), shows them in tabs.
# Run from the repo folder: python dashboard.py

import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from bidding_war import RIVAL_TYPES, p_original_wins, play, rival_weights

ROOT = Path(__file__).resolve().parent
# Colour roles for each mode. Dark mode uses its own steps of the same hues, not an inverted light mode.
THEMES = {
    "light": dict(SURFACE="#ffffff", PANEL="#f5f7fa", TEXT="#191919", TEXT2="#666666", GRID="#e6e6e6",
                  BLUE="#257de0", ORANGE="#f47230", AQUA="#00b894", GRAY="#9c9c9c", LEAK="#d6d6d6",
                  FAIL="#ec4647", OK="#008a17", SHADE=("#f5f7fa", "#e9eef5", "#dde5f0"),
                  BANNER_BG="#fde8e8", BANNER_FG="#9b1c1c", HOVER="#dce8f8"),
    "dark": dict(SURFACE="#191919", PANEL="#242424", TEXT="#efefef", TEXT2="#9c9c9c", GRID="#383838",
                 BLUE="#338ced", ORANGE="#e76624", AQUA="#00a888", GRAY="#6b6b6b", LEAK="#3a3a3a",
                 FAIL="#eb6263", OK="#0aac23", SHADE=("#1e1f22", "#23262b", "#29303a"),
                 BANNER_BG="#4a1d1d", BANNER_FG="#fca5a5", HOVER="#2c3a4d"),
}
MODELS = ["Base rate", "Market (raw)", "Market (calibrated)", "LR features only", "LR market + features",
          "Bayes net (expert)", "Bayes net (TAN)", "LR + fees (leakage check)"]



def apply_theme(mode):
    """Set the module-level colour names and matplotlib defaults for 'light' or 'dark'."""
    globals().update(THEMES[mode])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": TEXT,
                         "legend.labelcolor": TEXT})


apply_theme("light")


def load():
    r = ROOT / "results"
    d = {
        "deals": pd.read_csv(ROOT / "data/deals.csv", parse_dates=["Date Announced"]),
        "pred": pd.read_csv(ROOT / "data/predictions_test.csv"),
        "metrics": pd.read_csv(r / "test_metrics.csv"),
        "by_year": pd.read_csv(r / "completion_by_year.csv"),
        "coefs": pd.read_csv(r / "lr_coefficients.csv"),
        "frozen": json.loads((r / "frozen.json").read_text()),
        "bw": json.loads((r / "bidding_war_test.json").read_text()),
    }
    # make_fake_data.py gives every target a made-up CUSIP "F" + 5 digits; real data never looks like that
    d["synthetic"] = bool(d["deals"]["Target 6-digit CUSIP"].astype(str).str.fullmatch(r"F\d{5}").all())
    return d


def add_hover(fig, ax, artists, labels):
    """Tooltip on hover: artists[i] shows labels[i]."""
    tip = ax.annotate("", xy=(0, 0), xytext=(10, 10), textcoords="offset points", fontsize=8, color=TEXT,
                      bbox=dict(boxstyle="round,pad=0.4", fc=SURFACE, ec=GRID), zorder=10)
    tip.set_visible(False)

    def on_move(event):
        if event.inaxes is ax:
            for a, text in zip(artists, labels):
                if a.contains(event)[0]:
                    tip.xy = (event.xdata, event.ydata)
                    tip.set_text(text)
                    tip.set_visible(True)
                    fig.canvas.draw_idle()
                    return
        if tip.get_visible():
            tip.set_visible(False)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)


class Chart:
    """A matplotlib figure embedded in a tk frame."""
    def __init__(self, parent, size=(7, 4)):
        self.fig = plt.Figure(figsize=size, dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def new_ax(self):
        self.fig.clear()
        return self.fig.add_subplot(111)

    def draw(self):
        self.fig.tight_layout()
        self.canvas.draw_idle()


class Dashboard(tk.Tk):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.primary = d["frozen"]["primary"]
        self.title("Merger Arbitrage Deal Predictor")
        self.geometry("1100x720")
        self.style = ttk.Style(self)
        self.style.theme_use("clam")
        self.mode, self.current_tab = "light", 0
        self.build()

    def toggle_theme(self):
        """Switch day/night: remember the open tab, recolour, rebuild every tab."""
        self.current_tab = self.nb.index("current")
        self.mode = "dark" if self.mode == "light" else "light"
        self.build()

    def style_widgets(self):
        s = self.style
        s.configure(".", background=SURFACE, foreground=TEXT, fieldbackground=PANEL, bordercolor=GRID,
                    lightcolor=SURFACE, darkcolor=SURFACE, troughcolor=PANEL, arrowcolor=TEXT,
                    selectbackground=BLUE, selectforeground="#ffffff", insertcolor=TEXT, font=("Segoe UI", 10))
        s.configure("TNotebook", background=SURFACE, bordercolor=GRID)
        s.configure("TNotebook.Tab", padding=(14, 6), background=PANEL, foreground=TEXT2, bordercolor=GRID)
        # hovered tabs get a light blue tint; the open tab keeps the surface colour
        s.map("TNotebook.Tab", background=[("selected", SURFACE), ("active", HOVER)],
              foreground=[("selected", TEXT), ("active", TEXT)])
        s.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, foreground=TEXT)
        s.configure("Treeview.Heading", background=PANEL, foreground=TEXT)
        s.map("Treeview", background=[("selected", BLUE)], foreground=[("selected", "#ffffff")])
        s.map("Treeview.Heading", background=[("active", GRID)])
        s.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TEXT)],
              selectbackground=[("readonly", PANEL)], selectforeground=[("readonly", TEXT)])
        for w in ("TCheckbutton", "TRadiobutton"):
            s.configure(w, indicatorbackground=PANEL, indicatorforeground=TEXT)
            s.map(w, background=[("active", SURFACE)], indicatorbackground=[("selected", PANEL)])
        s.configure("TScale", background=GRAY)
        s.map("TScale", background=[("active", BLUE)])
        s.configure("TScrollbar", background=PANEL)
        s.configure("Tile.TLabel", font=("Segoe UI", 20, "bold"))
        s.configure("Sub.TLabel", foreground=TEXT2, font=("Segoe UI", 9))
        s.configure("Theme.TButton", background=SURFACE, foreground=TEXT, borderwidth=0, padding=(6, -2),
                    font=("Segoe UI Symbol", 11))
        s.map("Theme.TButton", background=[("active", HOVER)])
        # dropdown lists of the comboboxes are plain tk widgets
        self.option_add("*TCombobox*Listbox.background", PANEL)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", BLUE)

    def build(self):
        apply_theme(self.mode)
        for w in self.winfo_children():
            w.destroy()
        self.configure(bg=SURFACE)
        self.style_widgets()

        if self.d["synthetic"]:
            tk.Label(self, text="SYNTHETIC DATA: these numbers are fake, for testing only. Rerun the pipeline on the real data.",
                     bg=BANNER_BG, fg=BANNER_FG, font=("Segoe UI", 10, "bold"), pady=6).pack(fill="x")

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=8)
        for name, build in [("Overview", self.tab_overview), ("Model comparison", self.tab_models),
                            ("Calibration", self.tab_calibration), ("Feature effects", self.tab_features),
                            ("Deal explorer", self.tab_deals), ("Bidding war", self.tab_bidding)]:
            frame = ttk.Frame(self.nb, padding=10)
            self.nb.add(frame, text=name)
            build(frame)
        self.nb.select(self.current_tab)

        # moon in day mode, sun in night mode, at the right end of the tab bar
        icon = "\u263e" if self.mode == "light" else "\u2600"
        ttk.Button(self, text=icon, style="Theme.TButton", command=self.toggle_theme, cursor="hand2",
                   takefocus=False).place(in_=self.nb, relx=1.0, x=-2, y=3, anchor="ne")

    # Overview: headline tiles and completion rate by year
    def tab_overview(self, f):
        deals, m = self.d["deals"], self.d["metrics"]
        best = m[(m["model"] == self.primary) & (m["subgroup"] == "all")].iloc[0]
        market = m[(m["model"] == "Market (calibrated)") & (m["subgroup"] == "all")].iloc[0]
        tiles = ttk.Frame(f)
        tiles.pack(fill="x", pady=(0, 10))
        for value, label in [(f"{len(deals):,}", "deals, 2015-2024"),
                             (f"{deals['completion'].mean():.1%}", "completed"),
                             (f"{best['brier']:.4f}", f"test Brier, {self.primary}"),
                             (f"{market['brier']:.4f}", "test Brier, calibrated market")]:
            box = ttk.Frame(tiles, padding=(16, 8), relief="solid", borderwidth=1)
            box.pack(side="left", padx=(0, 10), fill="x", expand=True)
            ttk.Label(box, text=value, style="Tile.TLabel").pack(anchor="w")
            ttk.Label(box, text=label, style="Sub.TLabel").pack(anchor="w")

        chart = Chart(f)
        ax = chart.new_ax()
        cy = self.d["by_year"]
        shade = dict(zip(["train", "val", "test"], SHADE))
        for split, g in cy.groupby("split"):
            ax.axvspan(g["year"].min() - 0.5, g["year"].max() + 0.5, color=shade[split], lw=0, zorder=0)
            ax.text(g["year"].mean(), 0.98, split, ha="center", va="top", color=TEXT2, fontsize=8,
                    transform=ax.get_xaxis_transform())
        line, = ax.plot(cy["year"], cy["completion_rate"], color=BLUE, lw=2, marker="o", ms=8,
                        markeredgecolor=SURFACE, markeredgewidth=2)
        # Invisible dots, fatter than the markers, so each year has a hover target.
        pts = [ax.scatter([y], [r], s=200, alpha=0) for y, r in zip(cy["year"], cy["completion_rate"])]
        add_hover(chart.fig, ax, pts, [f"{y}: {r:.1%} of {n} deals completed\nhostile share {h:.1%}"
                                       for y, r, n, h in zip(cy["year"], cy["completion_rate"], cy["deals"], cy["hostile_share"])])
        ax.set_xticks(cy["year"])
        ax.set_ylim(min(0.75, cy["completion_rate"].min() - 0.02), 1.0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title("Share of deals completed, by announcement year", loc="left", color=TEXT, fontsize=10, pad=10)
        chart.draw()

    # Model comparison: Brier with 95% interval, subgroup switch
    def tab_models(self, f):
        top = ttk.Frame(f)
        top.pack(fill="x")
        ttk.Label(top, text="Deals:").pack(side="left")
        sub = tk.StringVar(value="all")
        for value, text in [("all", "All cash deals"), ("friendly", "Friendly at announcement")]:
            ttk.Radiobutton(top, text=text, value=value, variable=sub, command=lambda: redraw()).pack(side="left", padx=6)
        ttk.Label(top, text="Highlighted: primary model. Lower Brier is better.", style="Sub.TLabel").pack(side="right")
        chart = Chart(f)

        def redraw():
            m = self.d["metrics"]
            m = m[m["subgroup"] == sub.get()].set_index("model").loc[MODELS]
            ax = chart.new_ax()
            y = np.arange(len(m))
            colors = [BLUE if n == self.primary else (LEAK if "leakage" in n else GRAY) for n in m.index]
            bars = ax.barh(y, m["brier"], color=colors, height=0.6)
            ax.errorbar(m["brier"], y, xerr=[m["brier"] - m["brier_lo"], m["brier_hi"] - m["brier"]],
                        fmt="none", ecolor=TEXT2, elinewidth=1, capsize=3)
            for yi, v, n in zip(y, m["brier"], m.index):
                ax.text(0.001, yi, f" {v:.4f}", va="center", color=TEXT if "leakage" in n else "white", fontsize=8)
            add_hover(chart.fig, ax, bars, [f"{n}\nBrier {r.brier:.4f} (95% {r.brier_lo:.4f}-{r.brier_hi:.4f})\n"
                                            f"AUC {r.auc:.3f}  log loss {r.log_loss:.3f}  ECE {r.ece:.3f}"
                                            for n, r in m.iterrows()])
            ax.set_yticks(y, m.index)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Brier score on 2022-2024 test deals")
            first = m.iloc[0]
            ax.set_title(f"n = {int(first['n'])} deals, {int(first['failures'])} failed", loc="left", color=TEXT, fontsize=10)
            chart.draw()
        redraw()

    # Calibration: reliability curves for up to three models
    def tab_calibration(self, f):
        left = ttk.Frame(f)
        left.pack(side="left", fill="y", padx=(0, 10))
        ttk.Label(left, text="Models (pick up to 3)").pack(anchor="w", pady=(0, 6))
        picks = {n: tk.BooleanVar(value=n in ("Market (raw)", "Market (calibrated)", self.primary)) for n in MODELS}
        for n, v in picks.items():
            ttk.Checkbutton(left, text=n, variable=v, command=lambda: redraw()).pack(anchor="w")
        ttk.Label(left, text="\nBins: 6 equal-count groups\nof test deals.", style="Sub.TLabel").pack(anchor="w")
        chart = Chart(f, size=(6, 5))
        pred = self.d["pred"]

        def redraw():
            chosen = [n for n in MODELS if picks[n].get()][:3]   # three colours stay distinguishable
            ax = chart.new_ax()
            ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, ls="--")
            ax.text(0.97, 0.92, "perfect calibration", rotation=45, ha="right", color=TEXT2, fontsize=8)
            for name, color in zip(chosen, [BLUE, ORANGE, AQUA]):
                # rank() breaks ties so qcut still makes 6 bins when many deals share a probability.
                bins = pd.qcut(pred[f"p_{name}"].rank(method="first"), 6, labels=False)
                g = pred.groupby(bins).agg(p=(f"p_{name}", "mean"), y=("completion", "mean"), n=("completion", "size"))
                ax.plot(g["p"], g["y"], color=color, lw=2, marker="o", ms=8, markeredgecolor=SURFACE,
                        markeredgewidth=2, label=name)
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("Predicted completion probability")
            ax.set_ylabel("Actual completion rate")
            if chosen:
                ax.legend(frameon=False, loc="upper left")
            ax.set_title("Calibration on 2022-2024 test deals", loc="left", color=TEXT, fontsize=10)
            chart.draw()
        redraw()

    # Feature effects: LR coefficients
    def tab_features(self, f):
        ttk.Label(f, text="LR market + features: change in log-odds of completion per standard deviation. "
                          "Right of zero = more likely to complete.", style="Sub.TLabel").pack(anchor="w")
        chart = Chart(f)
        c = self.d["coefs"].sort_values("coef")
        ax = chart.new_ax()
        bars = ax.barh(c["input"], c["coef"], color=[ORANGE if v < 0 else BLUE for v in c["coef"]], height=0.6)
        add_hover(chart.fig, ax, bars, [f"{i}: {v:+.3f}" for i, v in zip(c["input"], c["coef"])])
        ax.axvline(0, color=TEXT2, lw=1)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Standardised coefficient")
        chart.draw()

    # Deal explorer: filterable table of test deals and each model's prediction
    def tab_deals(self, f):
        pred = self.d["pred"].copy()
        top = ttk.Frame(f)
        top.pack(fill="x", pady=(0, 6))
        year, outcome, att = tk.StringVar(value="All"), tk.StringVar(value="All"), tk.StringVar(value="All")
        for label, var, opts in [("Year", year, ["All"] + [str(y) for y in sorted(pred["year"].unique())]),
                                 ("Outcome", outcome, ["All", "Completed", "Failed"]),
                                 ("Attitude", att, ["All", "Friendly", "Hostile"])]:
            ttk.Label(top, text=label).pack(side="left", padx=(0, 4))
            cb = ttk.Combobox(top, textvariable=var, values=opts, width=10, state="readonly")
            cb.pack(side="left", padx=(0, 12))
            cb.bind("<<ComboboxSelected>>", lambda e: refresh())
        count = ttk.Label(top, style="Sub.TLabel")
        count.pack(side="right")

        body = ttk.PanedWindow(f, orient="horizontal")
        body.pack(fill="both", expand=True)
        tf = ttk.Frame(body)
        cols = ["SDC Deal No", "year", "outcome", "attitude", f"p_{self.primary}", "p_Market (calibrated)"]
        heads = ["Deal no", "Year", "Outcome", "Attitude", f"P(complete) {self.primary}", "P(complete) market"]
        tree = ttk.Treeview(tf, columns=cols, show="headings", height=20)
        for c, h in zip(cols, heads):
            # The default arg binds this column now. A bare lambda would sort every header by the last column.
            tree.heading(c, text=h, command=lambda c=c: sort_by(c))
            tree.column(c, width=190 if c.startswith("p_") else 80, anchor="center")
        sb = ttk.Scrollbar(tf, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        tree.tag_configure("failed", foreground=FAIL)
        body.add(tf, weight=3)
        cf = ttk.Frame(body)
        body.add(cf, weight=2)
        chart = Chart(cf, size=(4, 4))
        pred["outcome"] = np.where(pred["completion"] == 1, "Completed", "Failed")
        pred["attitude"] = np.where(pred["friendly"], "Friendly", "Hostile")
        state = {"sort": f"p_{self.primary}", "asc": True}

        def sort_by(c):
            state["asc"] = not state["asc"] if state["sort"] == c else True
            state["sort"] = c
            refresh()

        def refresh():
            v = pred
            if year.get() != "All":
                v = v[v["year"] == int(year.get())]
            if outcome.get() != "All":
                v = v[v["outcome"] == outcome.get()]
            if att.get() != "All":
                v = v[v["attitude"] == att.get()]
            v = v.sort_values(state["sort"], ascending=state["asc"])
            tree.delete(*tree.get_children())
            for i, r in v.iterrows():
                tree.insert("", "end", iid=str(i), tags=("failed",) if r["completion"] == 0 else (),
                            values=[r["SDC Deal No"], r["year"], r["outcome"], r["attitude"],
                                    f"{r[cols[4]]:.1%}", f"{r[cols[5]]:.1%}"])
            count.config(text=f"{len(v)} deals, {(v['completion'] == 0).sum()} failed. Click a row for every model.")

        def show(event):
            sel = tree.selection()
            if not sel:
                return
            r = pred.loc[int(sel[0])]
            ax = chart.new_ax()
            vals = [r[f"p_{m}"] for m in MODELS]
            ax.barh(MODELS, vals, color=[BLUE if m == self.primary else GRAY for m in MODELS], height=0.6)
            for i, v in enumerate(vals):
                ax.text(v, i, f" {v:.0%}", va="center", fontsize=8, color=TEXT)
            ax.invert_yaxis()
            ax.set_xlim(0, 1.15)
            ax.grid(axis="y", visible=False)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.set_title(f"Deal {r['SDC Deal No']} ({r['year']}): {r['outcome'].lower()}", loc="left",
                         color=OK if r["completion"] == 1 else FAIL, fontsize=10)
            ax.set_xlabel("Predicted P(completion)")
            chart.draw()

        tree.bind("<<TreeviewSelect>>", show)
        refresh()

    # Bidding war: interactive expectimax for one stylised deal
    def tab_bidding(self, f):
        bw = self.d["bw"]["params"]
        left = ttk.Frame(f)
        left.pack(side="left", fill="y", padx=(0, 12))
        vars_ = {}
        for key, label, lo, hi, default in [
                ("offer", "Initial premium over unaffected price", 0.0, 1.0, 0.30),
                ("h", "Original bidder's extra value (h)", 0.0, 0.5, bw["h"]),
                ("theta", "Rival strength (theta)", 0.25, 4.0, bw["theta"]),
                ("b", "Board's margin for its favourite (b)", 0.0, 0.6, bw["b"])]:
            ttk.Label(left, text=label).pack(anchor="w", pady=(8, 0))
            vars_[key] = tk.DoubleVar(value=default)
            val = ttk.Label(left, style="Sub.TLabel")
            ttk.Scale(left, from_=lo, to=hi, variable=vars_[key], length=260,
                      command=lambda e: redraw()).pack(anchor="w")
            val.pack(anchor="w")
            vars_[key + "_label"] = val
        backed = tk.BooleanVar(value=True)
        ttk.Checkbutton(left, text="Board backs the original bidder", variable=backed,
                        command=lambda: redraw()).pack(anchor="w", pady=(12, 0))
        ttk.Label(left, text=f"Defaults are the fitted values\nfrom results/bidding_war_test.json.",
                  style="Sub.TLabel").pack(anchor="w", pady=(12, 0))
        result = ttk.Label(left, style="Tile.TLabel")
        result.pack(anchor="w", pady=(16, 0))
        ttk.Label(left, text="P(original bidder prevails)", style="Sub.TLabel").pack(anchor="w")
        trace = tk.Text(left, width=46, height=9, wrap="none", font=("Consolas", 9), relief="flat", bg=PANEL, fg=TEXT, insertbackground=TEXT)
        trace.pack(anchor="w", pady=(12, 0))

        chart = Chart(f, size=(6, 5))

        def redraw():
            offer, h, theta, b = (vars_[k].get() for k in ("offer", "h", "theta", "b"))
            for k, v in [("offer", f"{offer:.0%}"), ("h", f"{h:.2f}"), ("theta", f"{theta:.2f}"), ("b", f"{b:.2f}")]:
                vars_[k + "_label"].config(text=v)
            a_backed = backed.get()
            k = 1.0 if a_backed else bw["k"]
            win, price = p_original_wins(1 + offer, a_backed, h, theta, b)
            result.config(text=f"{win * k:.0%}")

            lines = []
            for w, s in zip(rival_weights(theta), RIVAL_TYPES):
                winner, p = play(1 + offer, (1 + offer) * (1 + h), 1 + s, a_backed, b)
                lines.append(f"p={w:.2f}  rival {1 + s:.2f}x -> {'original' if winner == 'A' else 'rival'} wins at {p:.2f}x")
            lines.append(f"\nexpected price if original wins: {price:.2f}x")
            if not a_backed:
                lines.append(f"hostile: times P(defences let it through) = {k:.2f}")
            trace.delete("1.0", "end")
            trace.insert("1.0", "\n".join(lines))

            ax = chart.new_ax()
            prem = np.linspace(0, 1, 101)
            for bk, color, label in [(True, BLUE, "board backs original bidder"), (False, ORANGE, "original bid is hostile")]:
                kk = 1.0 if bk else bw["k"]
                ax.step(prem, [p_original_wins(1 + p, bk, h, theta, b)[0] * kk for p in prem], where="post",
                        color=color, lw=2, label=label)
            ax.axvline(offer, color=TEXT2, lw=1, ls=":")
            ax.plot([offer], [win * k], "o", color=BLUE if a_backed else ORANGE, ms=9, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.set_ylim(0, 1.02)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.set_xlabel("Initial premium over unaffected price")
            ax.set_ylabel("P(original acquirer prevails)")
            ax.legend(frameon=False, loc="lower right")
            ax.set_title("Expectimax bidding war", loc="left", color=TEXT, fontsize=10)
            chart.draw()
        redraw()


if __name__ == "__main__":
    try:
        data = load()
    except FileNotFoundError as e:
        raise SystemExit(f"Missing {e.filename}. Run the pipeline first: build_table.py, validate.py, "
                         f"test_run.py, bidding_war.py --test (see README).")
    Dashboard(data).mainloop()
