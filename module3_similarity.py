"""
MODULE 3 — NBA Player Cosine Similarity Analysis
==================================================
Replicates the style of Module3.ipynb (stock-market cosine similarity)
applied to 2024-25 NBA per-game statistics.

What this script does:
  1. Loads and cleans the NBA CSV
  2. Builds a composite score and identifies the top 3 performers
  3. Computes an N×N cosine similarity matrix across all players
  4. Plots a full heatmap of the similarity matrix (top 30 players)
  5. For each top-3 player: prints a ranked table + saves a bar chart
  6. Saves a combined 3-panel bar chart for easy side-by-side comparison

Output files:
  nba_similarity_heatmap.png
  nba_similarity_<player>.png   (one per top-3 player)
  nba_similarity_combined.png
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler, normalize
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings("ignore")

# ── Colour palette ─────────────────────────────────────────────────────────────
BG      = "#080818"
PANEL   = "#10102a"
GOLD    = "#FFD700"
ACCENT  = "#4fc3f7"
TEXT    = "#f0f0f0"
SUBTEXT = "#aaaacc"

ANCHOR_COLORS = [GOLD, "#e8e8e8", "#cd7f32"]   # gold / silver / bronze

# =============================================================================
# STEP 1 — LOAD & CLEAN DATA
# =============================================================================

df = pd.read_csv(r'C:\Users\dugla\Downloads\2024_25_NBA_Player Stats_Per_Game.csv')


# Keep combined-season row for traded players (labelled '2TM')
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
# STEP 2 — COMPOSITE SCORE → TOP 3 PERFORMERS
# =============================================================================

SCORE_COLS = ["PTS", "TRB", "AST", "STL", "BLK", "FG%"]
df["composite_score"] = MinMaxScaler().fit_transform(df[SCORE_COLS]).mean(axis=1)
df_sorted    = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
top3_players = df_sorted["Player"].head(3).tolist()

print("\n=== TOP 10 PERFORMERS (Composite Score) ===")
print(df_sorted[["Player","PTS","TRB","AST","STL","BLK","FG%","composite_score"]]
      .head(10).to_string(index=False))
print(f"\nAnchor players: {top3_players}")

# =============================================================================
# STEP 3 — COSINE SIMILARITY MATRIX
# =============================================================================

FEATURES = ["MP","FG%","3P%","FT%","TRB","AST","STL","BLK","TOV","PTS"]
feature_matrix = df[FEATURES].fillna(0).values

scaled = StandardScaler().fit_transform(feature_matrix)
X      = normalize(scaled, norm="l2")

cos_sim    = cosine_similarity(X)
cos_df     = pd.DataFrame(cos_sim,
                           index=df["Player"].values,
                           columns=df["Player"].values)

print(f"\nSimilarity matrix shape: {cos_df.shape}")
print(f"Diagonal check (all 1.0): {np.allclose(np.diag(cos_sim), 1.0)}")

# =============================================================================
# STEP 4 — FULL SIMILARITY HEATMAP (top 30 by composite score)
# =============================================================================

top30 = df_sorted["Player"].head(30).tolist()
heat_data = cos_df.loc[top30, top30]

fig, ax = plt.subplots(figsize=(16, 14))
mask = np.eye(len(top30), dtype=bool)
sns.heatmap(heat_data,
            annot=True, fmt=".2f",
            cmap="coolwarm",
            vmin=0.90, vmax=1.0,
            linewidths=0.4,
            linecolor="#222222",
            mask=mask,
            ax=ax,
            cbar_kws={"label": "Cosine Similarity", "shrink": 0.7},
            annot_kws={"size": 5.5})

ax.set_title("NBA 2024–25 — Cosine Similarity Matrix\n"
             "(Top 30 Players by Composite Performance Score)",
             fontsize=14, fontweight="bold", pad=16)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)
ax.tick_params(axis="both", which="both", length=0)
plt.tight_layout()
plt.savefig("nba_similarity_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved → nba_similarity_heatmap.png")

# =============================================================================
# STEP 5 — PER-PLAYER SIMILARITY TABLES & BAR CHARTS
# =============================================================================

def get_top_similar(anchor_player, top_n=10):
    """Return a ranked DataFrame of the top_n players most similar to anchor."""
    idx        = df[df["Player"] == anchor_player].index[0]
    anchor_vec = X[idx].reshape(1, -1)
    sims       = cosine_similarity(anchor_vec, X)[0]

    result = df.copy()
    result["similarity"] = sims
    result = (result[result["Player"] != anchor_player]
              .sort_values("similarity", ascending=False)
              .head(top_n)
              [["Player", "Pos", "PTS", "TRB", "AST", "FG%",
                "composite_score", "similarity"]]
              .reset_index(drop=True))
    result.index += 1
    result.index.name = "Rank"
    return result


def plot_similarity_bar(result, anchor_player, anchor_color, save_path, xlim=None):
    """Dark-themed horizontal bar chart of cosine similarity scores."""
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG)
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_visible(False)

    bars = ax.barh(result["Player"][::-1],
                   result["similarity"][::-1],
                   color=anchor_color, edgecolor="none", height=0.65, alpha=0.85)
    for bar, sim_val in zip(bars, result["similarity"][::-1]):
        ax.text(bar.get_width() + 0.00008,
                bar.get_y() + bar.get_height() / 2,
                f"{sim_val:.5f}", va="center", ha="left",
                color=TEXT, fontsize=9, fontweight="bold")

    ax.set_title(f"Top 10 Players Most Similar to  {anchor_player}  (2024-25)",
                 color=GOLD, fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Cosine Similarity Score", color=SUBTEXT, fontsize=10)
    ax.tick_params(colors=TEXT, labelsize=10)
    ax.xaxis.grid(True, color="#2a2a4a", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(*xlim)
    ax.set_facecolor(PANEL)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Saved → {save_path}")


# Pre-compute all results first so we can derive a single global x-axis range
all_results = {}
for player in top3_players:
    all_results[player] = get_top_similar(player, top_n=10)

global_lo = min(r["similarity"].min() for r in all_results.values()) - 0.002
global_hi = max(r["similarity"].max() for r in all_results.values())
global_padding = max((global_hi - global_lo) * 0.35, 0.0005)
GLOBAL_XLIM = (global_lo, global_hi + global_padding)
print(f"\nGlobal x-axis: {GLOBAL_XLIM[0]:.5f} → {GLOBAL_XLIM[1]:.5f}")

for player, color in zip(top3_players, ANCHOR_COLORS):
    print(f"\n{'='*60}")
    print(f"  MOST SIMILAR TO: {player.upper()}")
    print(f"{'='*60}")
    result = all_results[player]
    print(result.to_string())
    safe_name = player.replace(" ", "_").replace("'", "").replace("č","c").replace("ć","c")
    plot_similarity_bar(result, player, color,
                        f"nba_similarity_{safe_name}.png",
                        xlim=GLOBAL_XLIM)

# =============================================================================
# STEP 6 — COMBINED 3-PANEL CHART
# =============================================================================

fig, axes = plt.subplots(1, 3, figsize=(22, 7), facecolor=BG)
fig.suptitle("NBA 2024–25  ·  Most Similar Players to Top 3 Performers",
             color=GOLD, fontsize=15, fontweight="bold", y=1.01)

for ax, player, color in zip(axes, top3_players, ANCHOR_COLORS):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_visible(False)

    result = all_results[player]
    bars = ax.barh(result["Player"][::-1],
                   result["similarity"][::-1],
                   color=color, edgecolor="none", height=0.65, alpha=0.85)
    for bar, sim_val in zip(bars, result["similarity"][::-1]):
        ax.text(bar.get_width() + 0.00008,
                bar.get_y() + bar.get_height() / 2,
                f"{sim_val:.4f}", va="center", ha="left",
                color=TEXT, fontsize=7.5, fontweight="bold")

    ax.set_title(player, color=color, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Cosine Similarity", color=SUBTEXT, fontsize=9)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.xaxis.grid(True, color="#2a2a4a", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(*GLOBAL_XLIM)

plt.tight_layout()
plt.savefig("nba_similarity_combined.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("\nSaved → nba_similarity_combined.png")
