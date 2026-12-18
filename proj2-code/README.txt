EF1003 Project 2 - Do Happy Songs Have Bright Album Covers?
Hwang Donguk (20260276)


1. What is this project?
   I wanted to check if the mood of a song shows up in its album cover.
   I used three kinds of data about the same songs:
   - numbers : Spotify "valence" (0 = sad, 1 = happy) and energy
   - images  : album covers (brightness, saturation, average color)
   - text    : song titles (mood of each word, VADER sentiment)


2. Files
   01_collect_covers.py         cleans the Spotify data and downloads album covers from iTunes
   02_analyze_and_plot.py       analyzes the data and saves 6 charts
   data/spotify_songs.csv       raw song data (32,833 rows)
   data/covers/                 raw album covers (986 jpg files)
   data/albums_with_covers.csv  cleaned table (one row per album that has a cover)
   results/album_features.csv   cleaned table + brightness and saturation of each cover
   results/fig1 ~ fig6          charts


3. How to run
   pip3 install pandas numpy pillow matplotlib wordcloud vaderSentiment
   cd EF1003_Proj02_20260276_HwangDonguk
   python3 02_analyze_and_plot.py

   It prints the results and saves the charts in the results folder.
   Note: data/covers (986 images) is not on GitHub because there are too many files.
   Run 01 first to download them again, then run 02.
   (01 downloads everything again. It takes about 70 minutes because
    iTunes only allows about 20 searches per minute.)


4. Where the data comes from
   - Spotify songs: TidyTuesday 2020-01-21
     https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-01-21
   - Album covers: iTunes Search API (free, no key needed)
     https://itunes.apple.com/search?term=<artist album>&entity=album&limit=1


5. How I cleaned the data
   - removed songs with no title/artist/album, and songs that appear twice
   - made one row per album (average valence of its songs)
   - removed compilation albums like "Greatest Hits" or "Vol. 2"
   - picked 225 albums from each genre (1,350 in total)
   - kept a cover only when iTunes found the same artist -> 986 covers
   - titles: lowercase, cut "(feat. ...)" and "- Remix", removed common words like "the", "you"


6. How the libraries work (I checked their source code on GitHub)
   - Pillow: convert("HSV") uses V = max(R, G, B) as brightness and
     S = (max - min) / max as saturation. I tested (200, 100, 50) -> (14, 191, 200).
   - pandas: corr() gives the Pearson r = cov(x, y) / (std of x * std of y).
   - numpy: polyfit(x, y, 1) finds the best straight line (least squares).
   - vaderSentiment: it has 7,520 words scored by people. It adds up the scores
     and changes the total to -1 ~ +1 with sum / sqrt(sum^2 + 15).
   - wordcloud: a bigger weight makes a bigger word, and it puts the words
     where they don't overlap.
   - matplotlib: OffsetImage + AnnotationBbox draw a small cover at each point of chart 1.
