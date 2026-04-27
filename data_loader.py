from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
import streamlit as st


DATA_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
MIN_VOTES = 1_000
NULL_TOKEN = r"\N"
CHUNK_SIZE = 1_000_000
DOWNLOAD_CHUNK_SIZE = 1024 * 1024

IMDB_DATASET_URLS = {
    "title.basics.tsv.gz": "https://datasets.imdbws.com/title.basics.tsv.gz",
    "title.ratings.tsv.gz": "https://datasets.imdbws.com/title.ratings.tsv.gz",
    "title.crew.tsv.gz": "https://datasets.imdbws.com/title.crew.tsv.gz",
    "title.principals.tsv.gz": "https://datasets.imdbws.com/title.principals.tsv.gz",
    "name.basics.tsv.gz": "https://datasets.imdbws.com/name.basics.tsv.gz",
}

ACTOR_CATEGORIES = ["actor", "actress"]
MOVIE_JOIN_COLUMNS = [
    "tconst",
    "primaryTitle",
    "originalTitle",
    "startYear",
    "runtimeMinutes",
    "averageRating",
    "numVotes",
]


def _read_tsv(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        compression="gzip",
        dtype="string",
        usecols=usecols,
        na_values=[NULL_TOKEN],
        keep_default_na=False,
    )


def _empty_frame(columns: Iterable[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def _download_dataset_file(url: str, destination: Path) -> None:
    progress = st.progress(0, text=f"Downloading {destination.name}...")
    temp_destination = destination.with_name(f"{destination.name}.tmp")

    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            total_size = int(response.headers.get("content-length", 0))
            downloaded_size = 0

            with open(temp_destination, "wb") as file:
                for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                    if not chunk:
                        continue

                    file.write(chunk)
                    downloaded_size += len(chunk)

                    if total_size:
                        progress.progress(
                            min(downloaded_size / total_size, 1.0),
                            text=f"Downloading {destination.name}...",
                        )

        temp_destination.replace(destination)
        progress.progress(1.0, text=f"Downloaded {destination.name}")
        progress.empty()
    except Exception:
        if temp_destination.exists():
            temp_destination.unlink()
        progress.empty()
        raise


def _ensure_dataset_files(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in IMDB_DATASET_URLS.items():
        destination = data_dir / filename
        if not destination.exists():
            _download_dataset_file(url, destination)


def _movie_metadata(movies: pd.DataFrame) -> pd.DataFrame:
    return movies[MOVIE_JOIN_COLUMNS].drop_duplicates("tconst").reset_index(drop=True)


def _load_movies(data_dir: Path, min_votes: int) -> pd.DataFrame:
    basics = _read_tsv(
        data_dir / "title.basics.tsv.gz",
        usecols=[
            "tconst",
            "titleType",
            "primaryTitle",
            "originalTitle",
            "isAdult",
            "startYear",
            "runtimeMinutes",
            "genres",
        ],
    )
    ratings = _read_tsv(
        data_dir / "title.ratings.tsv.gz",
        usecols=["tconst", "averageRating", "numVotes"],
    )

    basics = basics.loc[basics["titleType"] == "movie"].copy()
    basics["startYear"] = pd.to_numeric(basics["startYear"], errors="coerce").astype("Int64")
    basics["runtimeMinutes"] = pd.to_numeric(
        basics["runtimeMinutes"],
        errors="coerce",
    ).astype("Int64")

    ratings["averageRating"] = pd.to_numeric(ratings["averageRating"], errors="coerce")
    ratings["numVotes"] = pd.to_numeric(ratings["numVotes"], errors="coerce").astype("Int64")

    basics["genres"] = basics["genres"].str.split(",")
    movies = basics.explode("genres", ignore_index=True)
    movies["genres"] = movies["genres"].replace("", pd.NA)

    movies = movies.merge(ratings, on="tconst", how="inner")
    movies = movies.loc[movies["numVotes"].ge(min_votes).fillna(False)].copy()

    return movies.reset_index(drop=True)


def _load_crew_without_names(data_dir: Path, movie_meta: pd.DataFrame) -> pd.DataFrame:
    crew = _read_tsv(
        data_dir / "title.crew.tsv.gz",
        usecols=["tconst", "directors", "writers"],
    )
    crew = crew.merge(movie_meta, on="tconst", how="inner")

    director_rows = _explode_crew_role(crew, "directors", "director")
    writer_rows = _explode_crew_role(crew, "writers", "writer")

    return pd.concat([director_rows, writer_rows], ignore_index=True)


def _explode_crew_role(crew: pd.DataFrame, source_column: str, role: str) -> pd.DataFrame:
    columns = MOVIE_JOIN_COLUMNS + [source_column]
    exploded = crew.loc[crew[source_column].notna(), columns].copy()
    exploded["nconst"] = exploded[source_column].str.split(",")
    exploded = exploded.explode("nconst", ignore_index=True)
    exploded["nconst"] = exploded["nconst"].str.strip()
    exploded = exploded.loc[exploded["nconst"].notna() & (exploded["nconst"] != "")].copy()
    exploded["crew_role"] = role

    return exploded.drop(columns=[source_column])


def _load_cast_without_names(data_dir: Path, movie_meta: pd.DataFrame) -> pd.DataFrame:
    movie_ids = set(movie_meta["tconst"].dropna().astype(str))
    chunks: list[pd.DataFrame] = []
    usecols = ["tconst", "ordering", "nconst", "category", "characters"]

    for chunk in pd.read_csv(
        data_dir / "title.principals.tsv.gz",
        sep="\t",
        compression="gzip",
        dtype="string",
        usecols=usecols,
        na_values=[NULL_TOKEN],
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
    ):
        chunk = chunk.loc[
            chunk["category"].isin(ACTOR_CATEGORIES) & chunk["tconst"].isin(movie_ids)
        ].copy()
        if not chunk.empty:
            chunks.append(chunk)

    if chunks:
        cast = pd.concat(chunks, ignore_index=True)
    else:
        cast = _empty_frame(usecols)

    cast["ordering"] = pd.to_numeric(cast["ordering"], errors="coerce").astype("Int64")

    return cast.merge(movie_meta, on="tconst", how="inner")


def _load_name_lookup(data_dir: Path, nconsts: Iterable[str]) -> pd.DataFrame:
    required_ids = {str(nconst) for nconst in pd.Series(nconsts, dtype="string").dropna()}
    usecols = ["nconst", "primaryName"]

    if not required_ids:
        return _empty_frame(usecols)

    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        data_dir / "name.basics.tsv.gz",
        sep="\t",
        compression="gzip",
        dtype="string",
        usecols=usecols,
        na_values=[NULL_TOKEN],
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
    ):
        chunk = chunk.loc[chunk["nconst"].isin(required_ids)].copy()
        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        return _empty_frame(usecols)

    return pd.concat(chunks, ignore_index=True).drop_duplicates("nconst")


@st.cache_data(show_spinner="Loading IMDb datasets...")
def load_all_data(
    data_dir: str | Path = DATA_DIR,
    min_votes: int = MIN_VOTES,
) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    _ensure_dataset_files(data_dir)

    movies = _load_movies(data_dir, min_votes=min_votes)
    movie_meta = _movie_metadata(movies)

    crew = _load_crew_without_names(data_dir, movie_meta)
    cast = _load_cast_without_names(data_dir, movie_meta)

    name_lookup = _load_name_lookup(
        data_dir,
        pd.concat([crew["nconst"], cast["nconst"]], ignore_index=True),
    )

    crew = crew.merge(name_lookup, on="nconst", how="left")
    cast = cast.merge(name_lookup, on="nconst", how="left")

    return {
        "movies": movies,
        "crew": crew,
        "cast": cast,
    }


if __name__ == "__main__":
    data = load_all_data()
    for name, frame in data.items():
        print(f"{name}: {frame.shape[0]:,} rows x {frame.shape[1]:,} columns")
