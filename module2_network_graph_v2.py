"""
MODULE 2 — NBA Player Network Graph (Option 2: Honest Two-Chart Approach)
=========================================================================
Why the original chart didn't show Jokić, Giannis, or Wembanyama:
  Network CENTRALITY rewards players who are similar to MANY others.
  Star players are statistical OUTLIERS — unique profiles, few peers.
  Role players cluster densely and dominate centrality metrics by design.

Option 2 fix:
  Chart 1 — Network graph:  kept as-is, but honestly labeled as
            "Most Statistically Common Player Types" (structural insight).
  Chart 2 — Replace the influence bar chart with a COMPOSITE SCORE bar chart
            that directly and transparently shows the top performers.
  Both charts coexist, each clearly labeled for what it actually measures.

Output files:
  nba_v2_network_graph.png          (dark network, top-10 most connected types)
  nba_v2_top10_composite.png        (gold bar chart, top-10 true performers)
  nba_v2_network_centrality.png     (centrality bar chart, labeled honestly)
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import MinMaxScaler, normalize
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings("ignore")

BG      = "#080818"
PANEL   = "#10102a"
GOLD    = "#FFD700"
ACCENT  = "#4fc3f7"
TEXT    = "#f0f0f0"
SUBTEXT = "#aaaacc"

# =============================================================================
# STEP 1 — LOAD & CLEAN
# =============================================================================

df = pd.read_csv("2024_25_NBA_Player_Stats_Per_Game.csv")

duped = df[df.duplicated("Player", keep=False)]["Player"].unique()
df    = pd.concat([
    df[~df["Player"].isin(duped)],
    df[(df["Player"].isin(duped)) & (df["Team"] == "2TM")]
], ignore_index=True)

stat_cols = ["MP","FG","FGA","FG%","3P","3PA","3P%","2P","2PA","2P%",
             "eFG%","FT","FTA","FT%","ORB","DRB","TRB","AST","STL","BLK","TOV","PF","PTS"]
for c in stat_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df[["FG%","3P%","FT%"]] = df[["FG%","3P%","FT%"]].fillna(0)
df = df[df["MP"] >= 5].reset_index(drop=True)
print(f"Clean dataset: {len(df)} players")

# =============================================================================
# STEP 2 — COMPOSITE SCORE
# =============================================================================

SCORE_COLS = ["PTS", "TRB", "AST", "STL", "BLK", "FG%"]
df["composite_score"] = MinMaxScaler().fit_transform(df[SCORE_COLS]).mean(axis=1)
scores_map = dict(zip(df["Player"], df["composite_score"]))

top3 = df.sort_values("composite_score", ascending=False)["Player"].head(3).tolist()
print(f"Top 3 performers: {top3}")

# =============================================================================
# STEP 3 — BUILD NETWORK (threshold 0.999 for sparse, readable graph)
# =============================================================================

FEATURES  = ["MP","FG%","3P%","FT%","TRB","AST","STL","BLK","TOV","PTS"]
THRESHOLD = 0.999

X          = normalize(df[FEATURES].fillna(0).values, norm="l2")
sim_matrix = cosine_similarity(X)
players    = df["Player"].tolist()
n          = len(players)

G = nx.Graph()
for p in players:
    G.add_node(p, composite=scores_map[p])

for i in range(n):
    for j in range(i + 1, n):
        w = float(sim_matrix[i, j])
        if w >= THRESHOLD:
            G.add_edge(players[i], players[j], weight=w)

print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# =============================================================================
# STEP 4 — CENTRALITY (purely structural — who connects to most similar peers)
# =============================================================================

eig_c = nx.eigenvector_centrality(G, weight="weight", max_iter=2000, tol=1e-5)
deg_c = nx.degree_centrality(G)
bet_c = nx.betweenness_centrality(G, weight="weight", normalized=True)

def norm_dict(d):
    vals = np.array(list(d.values()))
    mn, mx = vals.min(), vals.max()
    return {k: (v - mn) / (mx - mn) if mx > mn else 0.0 for k, v in d.items()}

eig_n = norm_dict(eig_c)
deg_n = norm_dict(deg_c)
bet_n = norm_dict(bet_c)

# Pure centrality — no composite blending — honest to what the network measures
centrality = {
    p: 0.55 * eig_n[p] + 0.25 * deg_n[p] + 0.20 * bet_n[p]
    for p in G.nodes()
}

top10_cent = sorted(centrality.items(), key=lambda x: -x[1])[:10]
top10_set  = {p for p, _ in top10_cent}

print("\n[Network Centrality — Most Common Statistical Types]")
print(f"  {'Rank':<5} {'Player':<30} {'Centrality':>10}  {'Composite':>9}")
print("  " + "-"*58)
for i, (p, sc) in enumerate(top10_cent, 1):
    print(f"  {i:<5} {p:<30} {sc:.4f}      {scores_map.get(p,0):.4f}")

# =============================================================================
# STEP 5 — NETWORK VISUALISATION (top-10 most connected + neighbours)
# Honestly labeled: "Most Common Statistical Types"
# =============================================================================

neighbours = set()
for p in top10_set:
    neighbours.update(G.neighbors(p))
sub_nodes = top10_set | neighbours
H   = G.subgraph(sub_nodes).copy()
pos = nx.spring_layout(H, weight="weight", seed=7, k=0.45, iterations=80)

fig, ax = plt.subplots(figsize=(18, 13), facecolor=BG)
ax.set_facecolor(BG)
ax.axis("off")

# Edges
edge_weights = [H[u][v]["weight"] for u, v in H.edges()]
max_w = max(edge_weights) if edge_weights else 1
for (u, v), ew in zip(H.edges(), edge_weights):
    alpha = 0.04 + 0.22 * (ew / max_w)
    lw    = 0.4  + 1.2  * (ew / max_w)
    color = "#5588cc" if (u in top10_set or v in top10_set) else "#2a3a6a"
    if u in top10_set or v in top10_set:
        alpha = min(alpha * 2.5, 0.55)
    ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
            color=color, alpha=alpha, linewidth=lw, zorder=1)

# Non-top-10 nodes
other_nodes  = [nd for nd in H.nodes() if nd not in top10_set]
other_cs     = [scores_map.get(nd, 0) for nd in other_nodes]
other_sizes  = [60 + 200 * scores_map.get(nd, 0) for nd in other_nodes]
nx.draw_networkx_nodes(H, pos, nodelist=other_nodes,
                       node_color=other_cs, cmap=plt.cm.cool,
                       vmin=0, vmax=df["composite_score"].max(),
                       node_size=other_sizes, alpha=0.6, ax=ax)

# Top-10 with glow
rank_colors = [GOLD, "#e8e8e8", "#cd7f32"] + [ACCENT] * 7
for rank, (player, _) in enumerate(top10_cent):
    if player not in pos:
        continue
    px, py = pos[player]
    base   = max(900 - rank * 60, 350)
    for mult, alph in [(3.0, 0.08), (2.0, 0.15), (1.4, 0.25)]:
        ax.scatter(px, py, s=base * mult, color=rank_colors[rank], alpha=alph, zorder=2)
    ax.scatter(px, py, s=base, color=rank_colors[rank], zorder=5,
               edgecolors="white", linewidths=1.2)
    lname = player.split()[-1]
    finit = player.split()[0][0] + "."
    label = f"#{rank+1} {finit} {lname}"
    ax.annotate(label, xy=(px, py), xytext=(px + 0.015, py + 0.042),
                color=rank_colors[rank], fontsize=8, fontweight="bold", zorder=7,
                bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none", alpha=0.6))

# Highlight top-3 TRUE performers separately with star markers
star_colors = [GOLD, "#e8e8e8", "#cd7f32"]
for player, col in zip(top3, star_colors):
    if player not in pos:
        continue
    px, py = pos[player]
    ax.scatter(px, py, s=600, marker="*", color=col, zorder=8,
               edgecolors="white", linewidths=1.0)
    ax.annotate(f"★ {player}", xy=(px, py), xytext=(px + 0.015, py - 0.055),
                color=col, fontsize=9, fontweight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec=col, alpha=0.85, lw=1))

ax.set_title("NBA 2024–25  ·  Player Statistical Similarity Network",
             color=GOLD, fontsize=17, fontweight="bold", pad=24)
ax.text(0.5, 0.97,
        f"Edges = cosine similarity ≥ {THRESHOLD}  ·  "
        "Highlighted circles = most statistically common player types  ·  "
        "★ Stars = top 3 composite performers",
        transform=ax.transAxes, ha="center", color=SUBTEXT, fontsize=9)

ax.legend(handles=[
    mpatches.Patch(color=GOLD,      label="#1 Most Common Type (network hub)"),
    mpatches.Patch(color="#e8e8e8", label="#2–3 Common Types"),
    mpatches.Patch(color=ACCENT,    label="#4–10 Common Types"),
    mpatches.Patch(color="#4a5a9a", label="1-hop neighbours"),
    plt.scatter([], [], marker="*", color=GOLD, s=120,
                label="★ Top 3 performers by composite score"),
], facecolor=PANEL, edgecolor="#333355", labelcolor=TEXT, fontsize=9, loc="lower left")

plt.tight_layout()
plt.savefig("nba_v2_network_graph.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("\nSaved → nba_v2_network_graph.png")

# =============================================================================
# STEP 6 — CHART A: CENTRALITY BAR (labeled honestly)
# =============================================================================

fig2, ax2 = plt.subplots(figsize=(13, 8), facecolor=BG)
ax2.set_facecolor(PANEL)
for sp in ax2.spines.values():
    sp.set_visible(False)

top10_rev   = list(reversed(top10_cent))
players_rev = [p for p, _ in top10_rev]
cent_rev    = [s for _, s in top10_rev]
cs_rev      = [scores_map.get(p, 0) for p in players_rev]
bar_cols    = [GOLD if rank == 9 else ACCENT
               for rank in range(len(players_rev))]  # gold for #1

bars = ax2.barh(players_rev, cent_rev, color=bar_cols, edgecolor="none", height=0.62)
for bar, cs, cent in zip(bars, cs_rev, cent_rev):
    ax2.text(bar.get_width() + 0.005,
             bar.get_y() + bar.get_height() / 2,
             f"centrality: {cent:.3f}  |  composite: {cs:.3f}",
             va="center", color=TEXT, fontsize=8.5)

ax2.set_title("Most Common Player Types by Network Centrality — 2024–25",
              color=GOLD, fontsize=13, fontweight="bold", pad=16)
ax2.set_xlabel(
    "Network Centrality Score  (eigenvector 55% · degree 25% · betweenness 20%)\n"
    "⚠  This measures statistical commonality — NOT performance level",
    color=SUBTEXT, fontsize=9)
ax2.tick_params(colors=TEXT, labelsize=10)
ax2.xaxis.grid(True, color="#2a2a4a", linewidth=0.6)
ax2.set_axisbelow(True)
ax2.set_xlim(0, max(cent_rev) * 1.45)

# Add annotation box explaining the distinction
ax2.text(0.97, 0.05,
         "Why aren't Jokić, Giannis & Wembanyama here?\n"
         "Stars are statistical outliers — unique profiles,\n"
         "few similar peers → lower network centrality.\n"
         "See the Composite Score chart for true top performers.",
         transform=ax2.transAxes, ha="right", va="bottom",
         color=SUBTEXT, fontsize=8,
         bbox=dict(boxstyle="round,pad=0.5", fc=PANEL, ec="#4fc3f7", alpha=0.9, lw=1))

plt.tight_layout()
plt.savefig("nba_v2_network_centrality.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("Saved → nba_v2_network_centrality.png")

# =============================================================================
# STEP 7 — CHART B: COMPOSITE SCORE BAR (the true top performers)
# =============================================================================

top10_comp  = df.sort_values("composite_score", ascending=False).head(10)
is_anchor   = top10_comp["Player"].isin(top3)

fig3, ax3 = plt.subplots(figsize=(13, 8), facecolor=BG)
ax3.set_facecolor(PANEL)
for sp in ax3.spines.values():
    sp.set_visible(False)

bar_colors3 = []
for p in top10_comp["Player"][::-1]:
    if p == top3[0]:       bar_colors3.append(GOLD)
    elif p == top3[1]:     bar_colors3.append("#e8e8e8")
    elif p == top3[2]:     bar_colors3.append("#cd7f32")
    else:                  bar_colors3.append(ACCENT)

bars3 = ax3.barh(top10_comp["Player"][::-1],
                 top10_comp["composite_score"][::-1],
                 color=bar_colors3, edgecolor="none", height=0.62)

stat_labels = dict(zip(top10_comp["Player"],
                       zip(top10_comp["PTS"], top10_comp["TRB"],
                           top10_comp["AST"], top10_comp["composite_score"])))

for bar, player in zip(bars3, top10_comp["Player"][::-1]):
    pts, trb, ast, cs = stat_labels[player]
    ax3.text(bar.get_width() + 0.003,
             bar.get_y() + bar.get_height() / 2,
             f"{cs:.3f}   ({pts}pts · {trb}reb · {ast}ast)",
             va="center", color=TEXT, fontsize=8.5)

ax3.set_title("Top 10 NBA Performers — Composite Score (2024–25)",
              color=GOLD, fontsize=14, fontweight="bold", pad=16)
ax3.set_xlabel(
    "Composite Score  (avg of Min-Max normalised PTS, TRB, AST, STL, BLK, FG%)\n"
    "★  This is the correct chart for identifying the best all-around performers",
    color=SUBTEXT, fontsize=9)
ax3.tick_params(colors=TEXT, labelsize=10)
ax3.xaxis.grid(True, color="#2a2a4a", linewidth=0.6)
ax3.set_axisbelow(True)
ax3.set_xlim(0, top10_comp["composite_score"].max() * 1.45)

ax3.legend(handles=[
    mpatches.Patch(color=GOLD,      label=f"#1 — {top3[0]}"),
    mpatches.Patch(color="#e8e8e8", label=f"#2 — {top3[1]}"),
    mpatches.Patch(color="#cd7f32", label=f"#3 — {top3[2]}"),
    mpatches.Patch(color=ACCENT,    label="Top 4–10"),
], facecolor=PANEL, edgecolor="#333355", labelcolor=TEXT, fontsize=9)

plt.tight_layout()
plt.savefig("nba_v2_top10_composite.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("Saved → nba_v2_top10_composite.png")

print("\nDone. Three charts produced:")
print("  nba_v2_network_graph.png       — network (stars marked with ★)")
print("  nba_v2_network_centrality.png  — centrality bar (labeled honestly)")
print("  nba_v2_top10_composite.png     — composite score bar (true top performers)")
