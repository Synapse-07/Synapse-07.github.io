# Program: Do Happy Songs Have Bright Album Covers? (Analysis & Visualization)
# Author: Hwang Donguk (20260276)
# Description: Links album covers (image), Spotify moods (numeric) and song titles (text),
#              prints the results and saves 6 charts in the results folder.

import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from wordcloud import WordCloud
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

STOP_WORDS = ["the", "and", "you", "your", "feat", "remix", "edit", "mix", "with", "for", "are", "get", "got",
              "that", "this", "i'm", "it's", "don't", "can't", "que", "por", "como"]
BLUE, ORANGE = "#4C6A92", "#F2A541"


class MoodAnalyzer:
    # Step 1: load the processed albums and the clean song list
    def __init__(self):
        self.albums = pd.read_csv("data/albums_with_covers.csv")
        self.songs = pd.read_csv("data/spotify_songs.csv").dropna(subset=["track_name"]).drop_duplicates(subset="track_id")
        self.songs["title"] = self.songs["track_name"].str.lower().str.split(" - ").str[0].str.split("(").str[0]
        os.makedirs("results", exist_ok=True)

    # Step 2: image -> numbers (HSV: S = saturation, V = brightness) and average color
    def cover_features(self):
        hsv_list, self.colors, self.small_covers = [], [], []
        for file_name in self.albums["cover_file"]:
            img = Image.open("data/covers/" + file_name).convert("RGB").resize((64, 64))
            hsv_list.append((np.array(img.convert("HSV")) / 255).mean(axis=(0, 1)))
            self.colors.append(np.array(img).mean(axis=(0, 1)) / 255)
            self.small_covers.append(img.resize((16, 16)))
        self.albums["saturation"] = [hsv[1] for hsv in hsv_list]
        self.albums["brightness"] = [hsv[2] for hsv in hsv_list]

    # Step 3: text -> average mood of the songs that use each title word (40+ songs)
    def word_mood(self):
        total, count = {}, {}
        for title, valence in zip(self.songs["title"], self.songs["valence"]):
            for word in set(title.split()):
                word = word.strip(".,!?\"'")
                if len(word) > 2 and word not in STOP_WORDS:
                    total[word] = total.get(word, 0) + valence
                    count[word] = count.get(word, 0) + 1
        moods = {w: total[w] / count[w] for w in count if count[w] >= 40}
        return sorted(moods, key=moods.get), count

    # Step 4: text -> VADER sentiment of each title (negative / neutral / positive)
    def title_sentiment(self):
        vader = SentimentIntensityAnalyzer()
        groups = {"Negative": [], "Neutral": [], "Positive": []}
        for title, valence in zip(self.songs["title"], self.songs["valence"]):
            score = vader.polarity_scores(title)["compound"]
            name = "Negative" if score < -0.05 else "Positive" if score > 0.05 else "Neutral"
            groups[name].append(valence)
        return groups


def save(fig, name):
    fig.savefig("results/" + name + ".png", dpi=200, bbox_inches="tight")


# Step 5: run the analysis and print the numbers
analyzer = MoodAnalyzer()
analyzer.cover_features()
albums = analyzer.albums
albums.drop(columns="cover_file").to_csv("results/album_features.csv", index=False)
r = albums["valence"].corr(albums["brightness"])
print("albums:", len(albums), "| valence vs brightness r =", round(r, 3),
      "| valence vs saturation r =", round(albums["valence"].corr(albums["saturation"]), 3))
print(albums.groupby("genre")[["valence", "brightness", "saturation"]].mean().round(3))
words, word_count = analyzer.word_mood()
print("saddest words:", words[:8], "\nhappiest words:", words[-8:])
groups = analyzer.title_sentiment()
for name in groups:
    print(f"{name} titles: {len(groups[name])} songs, mean valence = {np.mean(groups[name]):.3f}")

# Chart 1: every cover placed by music mood (x) and cover brightness (y)
fig, ax = plt.subplots(figsize=(12, 7))
for cover, x, y in zip(analyzer.small_covers, albums["valence"], albums["brightness"]):
    ax.add_artist(AnnotationBbox(OffsetImage(cover), (x, y), frameon=False))
slope, start = np.polyfit(albums["valence"], albums["brightness"], 1)
ax.plot([0, 1], [start, start + slope], color="crimson", lw=3, label=f"trend line (r = {r:.2f})")
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Song mood: valence (0 = sad, 1 = happy)",
       ylabel="Cover brightness (0 = black, 1 = white)", title="Every album cover, placed by its music mood")
ax.legend()
save(fig, "fig1_cover_scatter")

# Chart 2: color barcode - one stripe = one cover's average color, sorted sad -> happy
genres = sorted(albums["genre"].unique())
fig, axes = plt.subplots(len(genres), 1, figsize=(12, 6))
for ax, genre in zip(axes, genres):
    part = albums[albums["genre"] == genre].sort_values("valence")
    ax.imshow([[analyzer.colors[k] for k in part.index]], aspect="auto")
    ax.set(xticks=[], yticks=[])
    ax.set_ylabel(genre, rotation=0, ha="right", va="center", fontsize=12)
axes[0].set_title("Average cover color of each album, by genre (sad songs → happy songs)")
save(fig, "fig2_color_barcode")

# Chart 3: happy vs sad albums - mean brightness and saturation
happy, sad = albums[albums["valence"] >= 0.6], albums[albums["valence"] <= 0.4]
table = pd.DataFrame({f"Sad (valence ≤ 0.4, n={len(sad)})": sad[["brightness", "saturation"]].mean(),
                      f"Happy (valence ≥ 0.6, n={len(happy)})": happy[["brightness", "saturation"]].mean()})
ax = table.plot.bar(color=[BLUE, ORANGE], rot=0, ylim=(0, 1), figsize=(7, 5), title="Covers of happy vs sad albums")
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.2f")
save(ax.figure, "fig3_happy_vs_sad")

# Chart 4: word clouds of the 30 saddest and 30 happiest title words (size = how often used)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, side, color in [(axes[0], words[:30], BLUE), (axes[1], words[-30:], ORANGE)]:
    cloud = WordCloud(width=700, height=450, background_color="white", color_func=lambda *a, **k: color)
    ax.imshow(cloud.generate_from_frequencies({w: word_count[w] for w in side}))
    ax.axis("off")
axes[0].set_title("Sad-leaning title words", fontsize=15)
axes[1].set_title("Happy-leaning title words", fontsize=15)
save(fig, "fig4_word_clouds")

# Chart 5: time trend - mean song mood by release decade (decades with 100+ songs)
decade = analyzer.songs["track_album_release_date"].str[:3] + "0s"
by_decade = analyzer.songs.groupby(decade)["valence"].agg(["count", "mean"])
by_decade = by_decade[by_decade["count"] >= 100]
fig, ax = plt.subplots(figsize=(9, 5))
by_decade["mean"].plot(ax=ax, marker="o", color=ORANGE, lw=2.5, ylim=(0.3, 0.8),
                       xlabel="Release decade", ylabel="Mean valence", title="Are songs getting sadder?")
save(fig, "fig5_decade_trend")

# Chart 6: does a positive title mean a happy sound? (VADER vs Spotify valence)
means = [np.mean(groups[name]) for name in groups]
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(list(groups), means, color=[BLUE, "lightgray", ORANGE])
ax.bar_label(bars, labels=[f"{m:.3f}\n(n={len(groups[g])})" for m, g in zip(means, groups)])
ax.set(ylim=(0, 0.7), xlabel="Title sentiment (VADER)", ylabel="Mean song valence", title="Title words vs actual sound")
save(fig, "fig6_title_sentiment")
print("6 charts saved in results/")
