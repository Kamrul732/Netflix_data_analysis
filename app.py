from flask import Flask, render_template
import pandas as pd

app = Flask(__name__)

CSV_PATH = "data/mymoviedb.csv"


def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, lineterminator="\n")

    # Release_Date -> year
    df["Release_Date"] = pd.to_datetime(df["Release_Date"], errors="coerce").dt.year

    # drop noisy cols if present
    df = df.drop(columns=[c for c in ["Overview", "Original_Language", "Poster_Url"] if c in df.columns], errors="ignore")

    # categorize Vote_Average by quartiles
    va = df["Vote_Average"]
    q = va.quantile([0.0, 0.25, 0.50, 0.75, 1.0]).tolist()
    labels = ["not_popular", "below_avg", "average", "popular"]
    df["Vote_Average_Category"] = pd.cut(va, bins=q, labels=labels, duplicates="drop")

    df = df.dropna(subset=["Release_Date", "Genre", "Popularity", "Vote_Count", "Vote_Average_Category"]).copy()

    # split + explode Genre
    df["Genre"] = df["Genre"].astype(str).str.split(", ")
    df = df.explode("Genre").reset_index(drop=True)

    return df


# Load once (simple approach for small/medium CSVs)
DF = load_and_clean(CSV_PATH)


@app.route("/")
def index():
    # Top genres
    genre_counts = DF["Genre"].value_counts().head(15)
    top_genres = list(zip(genre_counts.index.tolist(), genre_counts.values.tolist()))

    # Vote category distribution
    vote_counts = DF["Vote_Average_Category"].value_counts()
    vote_dist = list(zip(vote_counts.index.astype(str).tolist(), vote_counts.values.tolist()))

    # Top 10 movies by popularity (unique titles)
    # Because we exploded Genre, we deduplicate by Title for "top movies"
    top_movies = (
        DF.sort_values("Popularity", ascending=False)
          .drop_duplicates(subset=["Title"])
          .head(10)[["Title", "Release_Date", "Popularity", "Vote_Count"]]
          .to_dict(orient="records")
    )

    # Movies per year (unique titles) top 10 years
    movies_per_year = (
        DF.groupby("Release_Date")["Title"]
          .nunique()
          .sort_values(ascending=False)
          .head(10)
    )
    years = list(zip(movies_per_year.index.astype(int).tolist(), movies_per_year.values.tolist()))

    return render_template(
        "index.html",
        top_genres=top_genres,
        vote_dist=vote_dist,
        top_movies=top_movies,
        years=years,
        total_rows=int(DF.shape[0]),
        unique_movies=int(DF["Title"].nunique())
    )


if __name__ == "__main__":
    app.run(debug=True)
