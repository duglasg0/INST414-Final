"""
MODULE 4 — NBA Player K-Means Clustering Analysis
===================================================
Replicates the full visualisation suite of spotify_clustering.ipynb
applied to 2024-25 NBA per-game statistics.

Visualisations produced (matching spotify notebook structure):
  fig1  Elbow + Silhouette side-by-side   → nba_fig1_elbow_silhouette.png
  fig2  PCA scatter coloured by cluster   → nba_fig2_pca_clusters.png
  fig3  Radar charts — one per cluster    → nba_fig3_radar_profiles.png
  fig4  Centroid feature heatmap          → nba_fig4_centroid_heatmap.png
  fig5  Composite score by cluster (box)  → nba_fig5_score_by_cluster.png
  fig6  Position distribution per cluster → nba_fig6_position_per_cluster.png
  fig7  Pairplot of key stats by cluster  → nba_fig7_pairplot.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler, normalize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.family"] = "DejaVu Sans"

# Colour palette (mirrors Spotify notebook palette structure)
PALETTE = ["#1DB954", "#1565C0", "#E53935", "#F9A825", "#6A1B9A"]

# =============================================================================
# STEP 1 — LOAD & CLEAN DATA
# =============================================================================

df = pd.read_csv("2024_25_NBA_Player_Stats_Per_Game.csv")

# Traded players appear multiple times; keep only the '2TM' combined row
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

# Composite score — used for fig5 box plot (mirrors 'total_streams' in spotify)
SCORE_COLS = ["PTS","TRB","AST","STL","BLK","FG%"]
df["composite_score"] = MinMaxScaler().fit_transform(df[SCORE_COLS]).mean(axis=1)

# =============================================================================
# STEP 2 — FEATURE SELECTION & NORMALISATION
# =============================================================================
# Match the spotify notebook: StandardScaler then feed to KMeans.
# Features span scoring, efficiency, rebounding, playmaking, and defense.

features = ["PTS", "TRB", "AST", "STL", "BLK", "FG%", "3P%", "FT%", "TOV", "MP"]

X_raw = df[features].fillna(0)
scaler = StandardScaler()
X      = scaler.fit_transform(X_raw)

print("\nFeature means after scaling (should be ~0):")
print(pd.DataFrame(X, columns=features).mean().round(4).to_string())
print("\nFeature std after scaling (should be ~1):")
print(pd.DataFrame(X, columns=features).std().round(4).to_string())

# =============================================================================
# FIG 1 — ELBOW METHOD & SILHOUETTE SCORE  (mirrors spotify fig 1)
# =============================================================================

inertias     = []
silhouettes  = []
K_range      = range(2, 11)

for k in K_range:
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X, labels))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Selecting K: Elbow Method & Silhouette Score",
             fontsize=15, fontweight="bold", y=1.01)

# Elbow
ax1 = axes[0]
ax1.plot(list(K_range), inertias, "o-", color="#1DB954", linewidth=2.5, markersize=8)
ax1.axvline(x=5, color="#E53935", linestyle="--", linewidth=1.8, label="Chosen k=5")
ax1.set_xlabel("Number of Clusters (k)", fontsize=12)
ax1.set_ylabel("Inertia (Within-Cluster SS)", fontsize=12)
ax1.set_title("Elbow Method", fontsize=13, fontweight="bold")
ax1.legend(fontsize=11)
ax1.grid(alpha=0.3)
ax1.set_xticks(list(K_range))
for k, v in zip(K_range, inertias):
    ax1.annotate(f"{v:.0f}", (k, v), textcoords="offset points",
                 xytext=(0, 10), ha="center", fontsize=8)

# Silhouette
ax2 = axes[1]
ax2.plot(list(K_range), silhouettes, "s-", color="#1565C0", linewidth=2.5, markersize=8)
ax2.axvline(x=5, color="#E53935", linestyle="--", linewidth=1.8, label="Chosen k=5")
ax2.set_xlabel("Number of Clusters (k)", fontsize=12)
ax2.set_ylabel("Silhouette Score", fontsize=12)
ax2.set_title("Silhouette Score", fontsize=13, fontweight="bold")
ax2.legend(fontsize=11)
ax2.grid(alpha=0.3)
ax2.set_xticks(list(K_range))
for k, v in zip(K_range, silhouettes):
    ax2.annotate(f"{v:.2f}", (k, v), textcoords="offset points",
                 xytext=(0, 10), ha="center", fontsize=8)

plt.tight_layout()
plt.savefig("nba_fig1_elbow_silhouette.png", bbox_inches="tight")
plt.close()
print("\nSaved → nba_fig1_elbow_silhouette.png")

# =============================================================================
# FIT FINAL MODEL  (k=5)
# =============================================================================

K        = 5
km_final = KMeans(n_clusters=K, random_state=42, n_init=10)
df["cluster"] = km_final.fit_predict(X)

# Label each cluster with a basketball archetype name
CLUSTER_NAMES = {
    0: "Elite Stars",
    1: "3-&-D Wings",
    2: "Scoring Guards",
    3: "Rim Protectors",
    4: "Bench Roleplayers",
}

# Auto-assign archetype names based on cluster mean composite score
# (highest composite = Elite Stars, etc.) so naming is always data-driven
cluster_means_cs = df.groupby("cluster")["composite_score"].mean().sort_values(ascending=False)
archetype_order  = ["Elite Stars", "3-&-D Wings", "Scoring Guards",
                    "Rim Protectors", "Bench Roleplayers"]
CLUSTER_NAMES = {int(c): archetype_order[i]
                 for i, c in enumerate(cluster_means_cs.index)}

df["cluster_name"] = df["cluster"].map(CLUSTER_NAMES)

print("\nCluster sizes:")
print(df.groupby(["cluster", "cluster_name"]).size()
        .reset_index(name="count").to_string(index=False))

print("\nSample players per cluster:")
for c in range(K):
    players = df[df["cluster"] == c]["Player"].values[:5]
    print(f"  Cluster {c} – {CLUSTER_NAMES[c]}: {', '.join(players)}")

# =============================================================================
# FIG 2 — PCA SCATTER PLOT  (mirrors spotify fig 2)
# =============================================================================

pca    = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X)
df["pc1"] = coords[:, 0]
df["pc2"] = coords[:, 1]
var1, var2 = pca.explained_variance_ratio_ * 100

fig, ax = plt.subplots(figsize=(12, 8))
for c in range(K):
    mask = df["cluster"] == c
    ax.scatter(df.loc[mask, "pc1"], df.loc[mask, "pc2"],
               color=PALETTE[c], label=CLUSTER_NAMES[c],
               s=80, alpha=0.80, edgecolors="white", linewidth=0.5)

# Annotate top 15 by composite score
top_players = df.nlargest(15, "composite_score")
for _, row in top_players.iterrows():
    ax.annotate(row["Player"], (row["pc1"], row["pc2"]),
                fontsize=6.5, alpha=0.9,
                xytext=(4, 4), textcoords="offset points")

# Plot cluster centroids in PCA space
centers_pca = pca.transform(km_final.cluster_centers_)
ax.scatter(centers_pca[:, 0], centers_pca[:, 1],
           marker="*", s=350, color="black", zorder=5, label="Centroids")

ax.set_xlabel(f"PC1 ({var1:.1f}% variance)", fontsize=12)
ax.set_ylabel(f"PC2 ({var2:.1f}% variance)", fontsize=12)
ax.set_title("K-Means Clusters Visualized via PCA\n(NBA 2024–25 Per-Game Stats)",
             fontsize=14, fontweight="bold")
ax.legend(fontsize=10, loc="upper right")
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("nba_fig2_pca_clusters.png", bbox_inches="tight")
plt.close()
print("Saved → nba_fig2_pca_clusters.png")

# =============================================================================
# FIG 3 — RADAR CHARTS — CLUSTER AUDIO PROFILES  (mirrors spotify fig 3)
# =============================================================================
# Use the four most interpretable stats for the radar (matching radar
# feature count in the spotify notebook).

radar_features = ["PTS", "TRB", "AST", "STL"]
cluster_means  = df.groupby("cluster")[radar_features].mean()

# Normalise to [0, 1] per feature so all axes have the same scale
for feat in radar_features:
    mn = cluster_means[feat].min()
    mx = cluster_means[feat].max()
    cluster_means[feat] = (cluster_means[feat] - mn) / (mx - mn) if mx > mn else 0

angles = np.linspace(0, 2 * np.pi, len(radar_features), endpoint=False).tolist()
angles += angles[:1]

fig, axes = plt.subplots(1, K, figsize=(20, 4), subplot_kw=dict(polar=True))
fig.suptitle("Stat Profiles by Cluster (Radar Charts)",
             fontsize=14, fontweight="bold", y=1.04)

for c, ax in enumerate(axes):
    values = cluster_means.loc[c].tolist()
    values += values[:1]
    ax.plot(angles, values, color=PALETTE[c], linewidth=2)
    ax.fill(angles, values, color=PALETTE[c], alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_features, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(["0.25", "0.5", "0.75"], fontsize=6)
    ax.set_title(f"Cluster {c}\n{CLUSTER_NAMES[c]}",
                 fontsize=9, fontweight="bold", pad=12)
    ax.grid(color="grey", alpha=0.3)

plt.tight_layout()
plt.savefig("nba_fig3_radar_profiles.png", bbox_inches="tight")
plt.close()
print("Saved → nba_fig3_radar_profiles.png")

# =============================================================================
# FIG 4 — CENTROID FEATURE HEATMAP  (mirrors spotify fig 4)
# =============================================================================

centroid_df   = df.groupby("cluster")[features].mean()
centroid_df.index = [f"C{i}: {CLUSTER_NAMES[i]}" for i in centroid_df.index]

# Normalise each column to [0,1] for visual comparison (mirrors BPM scaling)
centroid_norm = centroid_df.copy()
for col in centroid_norm.columns:
    mn = centroid_norm[col].min()
    mx = centroid_norm[col].max()
    centroid_norm[col] = (centroid_norm[col] - mn) / (mx - mn) if mx > mn else 0

fig, ax = plt.subplots(figsize=(13, 4))
sns.heatmap(centroid_norm,
            annot=centroid_df.round(1), fmt="g",
            cmap="RdYlGn", ax=ax,
            linewidths=0.5,
            cbar_kws={"label": "Normalised Value (0–1 per feature)"})
ax.set_title("Cluster Centroids — Feature Heatmap",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Stat Feature", fontsize=11)
ax.set_ylabel("")
plt.tight_layout()
plt.savefig("nba_fig4_centroid_heatmap.png", bbox_inches="tight")
plt.close()
print("Saved → nba_fig4_centroid_heatmap.png")

# =============================================================================
# FIG 5 — COMPOSITE SCORE BY CLUSTER (BOX PLOT)  (mirrors spotify fig 5)
# =============================================================================

order = [CLUSTER_NAMES[i] for i in range(K)]

fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=df, x="cluster_name", y="composite_score",
            order=order, palette=PALETTE, ax=ax,
            boxprops=dict(alpha=0.8), width=0.55)
sns.stripplot(data=df, x="cluster_name", y="composite_score",
              order=order, palette=PALETTE, ax=ax,
              size=4, alpha=0.5, jitter=True)

# Annotate top player per cluster
for c in range(K):
    top = df[df["cluster"] == c].nlargest(1, "composite_score").iloc[0]
    x_pos = order.index(CLUSTER_NAMES[c])
    ax.annotate(top["Player"],
                xy=(x_pos, top["composite_score"]),
                xytext=(x_pos + 0.3, top["composite_score"] + 0.01),
                fontsize=7.5, color="#333333",
                arrowprops=dict(arrowstyle="->", color="grey", lw=0.8))

ax.set_title("Composite Performance Score by Cluster",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Cluster", fontsize=11)
ax.set_ylabel("Composite Score", fontsize=11)
ax.set_xticklabels(order, rotation=12, ha="right", fontsize=10)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("nba_fig5_score_by_cluster.png", bbox_inches="tight")
plt.close()
print("Saved → nba_fig5_score_by_cluster.png")

# =============================================================================
# FIG 6 — POSITION DISTRIBUTION PER CLUSTER  (mirrors spotify genre fig 6)
# =============================================================================

fig, axes = plt.subplots(1, K, figsize=(22, 5))
fig.suptitle("Player Position Distribution per Cluster",
             fontsize=14, fontweight="bold")

for c, ax in enumerate(axes):
    pos_counts = df[df["cluster"] == c]["Pos"].value_counts().head(6)
    bars = ax.barh(pos_counts.index[::-1], pos_counts.values[::-1],
                   color=PALETTE[c], alpha=0.85, edgecolor="white")
    ax.set_title(f"{CLUSTER_NAMES[c]}\n(n={len(df[df['cluster']==c])})",
                 fontsize=9, fontweight="bold", color=PALETTE[c])
    ax.set_xlabel("# Players", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, pos_counts.values[::-1]):
        ax.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=9)

plt.tight_layout()
plt.savefig("nba_fig6_position_per_cluster.png", bbox_inches="tight")
plt.close()
print("Saved → nba_fig6_position_per_cluster.png")

# =============================================================================
# FIG 7 — PAIRPLOT  (mirrors spotify fig 7)
# =============================================================================

pair_features = ["PTS", "TRB", "AST", "STL"]
SHORT_NAMES   = {CLUSTER_NAMES[i]: f"C{i}: {CLUSTER_NAMES[i]}" for i in range(K)}
pair_df       = df[pair_features + ["cluster_name"]].copy()
pair_df["cluster_label"] = pair_df["cluster_name"].map(SHORT_NAMES)
palette_dict  = {SHORT_NAMES[CLUSTER_NAMES[i]]: PALETTE[i] for i in range(K)}

g = sns.pairplot(pair_df, hue="cluster_label", palette=palette_dict,
                 plot_kws={"alpha": 0.60, "s": 35},
                 diag_kind="kde", corner=False)
g.fig.suptitle("Pairwise Stat Relationships by Cluster", y=1.02,
               fontsize=13, fontweight="bold")

g.legend.remove()
handles = [mpatches.Patch(color=PALETTE[i],
                           label=f"C{i}: {CLUSTER_NAMES[i]}") for i in range(K)]
g.fig.legend(handles=handles, title="Cluster",
             title_fontsize=10, fontsize=9,
             loc="upper right", bbox_to_anchor=(1.0, 1.0),
             framealpha=0.9, edgecolor="#cccccc",
             handlelength=1.2, handleheight=1.0)
plt.savefig("nba_fig7_pairplot.png", bbox_inches="tight")
plt.close()
print("Saved → nba_fig7_pairplot.png")

# =============================================================================
# SUMMARY TABLE  (mirrors spotify cell 23)
# =============================================================================

summary = df.groupby("cluster_name").agg(
    Count        = ("Player",          "count"),
    Avg_Score    = ("composite_score", "mean"),
    Avg_PTS      = ("PTS",             "mean"),
    Avg_TRB      = ("TRB",             "mean"),
    Avg_AST      = ("AST",             "mean"),
    Avg_STL      = ("STL",             "mean"),
    Avg_BLK      = ("BLK",             "mean"),
    Avg_FG_pct   = ("FG%",             "mean"),
    Avg_MP       = ("MP",              "mean"),
).round(2)

print("\n=== Cluster Summary Table ===")
print(summary.to_string())

print("\n=== Top 3 Players per Cluster ===")
for c in range(K):
    examples = (df[df["cluster"] == c]
                .nlargest(3, "composite_score")
                [["Player", "Pos", "PTS", "TRB", "AST", "composite_score"]])
    print(f"\nCluster {c} – {CLUSTER_NAMES[c]}:")
    print(examples.to_string(index=False))

# Save enriched results
df[["Player","Team","Pos","MP","PTS","TRB","AST","STL","BLK",
    "FG%","3P%","FT%","TOV","composite_score","cluster","cluster_name"]
   ].to_csv("nba_clustering_results.csv", index=False)
print("\nFull results saved → nba_clustering_results.csv")

print("\nAll output files:")
for f in ["nba_fig1_elbow_silhouette.png","nba_fig2_pca_clusters.png",
          "nba_fig3_radar_profiles.png","nba_fig4_centroid_heatmap.png",
          "nba_fig5_score_by_cluster.png","nba_fig6_position_per_cluster.png",
          "nba_fig7_pairplot.png","nba_clustering_results.csv"]:
    print(f"  {f}")
