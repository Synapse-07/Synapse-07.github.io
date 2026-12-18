# Program: Collect Album Covers (Data Collection & Cleaning)
# Author: Hwang Donguk (20260276)
# Description: Cleans the Spotify song data, makes one row per album,
#              and downloads each album cover from the iTunes Search API.

import os, json, time, urllib.request, urllib.parse
import pandas as pd

os.makedirs("data/covers", exist_ok=True)

# Step 1: load the raw data and remove empty or repeated songs
songs = pd.read_csv("data/spotify_songs.csv")
songs = songs.dropna(subset=["track_name", "track_artist", "track_album_name"]).drop_duplicates(subset="track_id")
print("clean songs:", len(songs))

# Step 2: one row per album (mood = average of its songs), no compilation albums
albums = songs.groupby("track_album_id").agg(album=("track_album_name", "first"), artist=("track_artist", "first"),
                                             genre=("playlist_genre", "first"), valence=("valence", "mean"),
                                             energy=("energy", "mean")).reset_index()
for word in ["hits", "best of", "vol.", "playlist", "collection"]:
    albums = albums[~albums["album"].str.lower().str.contains(word, regex=False)]
sample = albums.groupby("genre").sample(n=225, random_state=42)    # 225 x 6 genres = 1350 albums
print("albums:", len(albums), "/ sampled:", len(sample))

# Step 3: search each album on iTunes and save the cover (only when the artist is the same)
found = []
for row in sample.itertuples():
    name = row.album.split("(")[0].split("[")[0].split(" - ")[0].strip()
    query = urllib.parse.urlencode({"term": row.artist + " " + name, "entity": "album", "limit": 1})
    try:
        result = json.loads(urllib.request.urlopen("https://itunes.apple.com/search?" + query).read())["results"]
    except Exception as error:
        print("request failed, wait 30 s:", error)
        time.sleep(30)
        continue
    if len(result) > 0 and row.artist.lower() in result[0]["artistName"].lower():
        urllib.request.urlretrieve(result[0]["artworkUrl100"].replace("100x100", "300x300"),
                                   "data/covers/" + row.track_album_id + ".jpg")
        found.append([row.track_album_id, row.track_album_id + ".jpg"])
        print(len(found), row.artist, "-", name)
    time.sleep(3)   # iTunes allows about 20 requests per minute

# Step 4: save the processed table (only albums that have a cover)
covers = pd.DataFrame(found, columns=["track_album_id", "cover_file"])
sample.merge(covers, on="track_album_id").to_csv("data/albums_with_covers.csv", index=False)
print("done! albums with covers:", len(covers))
