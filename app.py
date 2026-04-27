from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from data_loader import load_all_data


BUDGET_TIERS = ["Low (<$5M)", "Mid ($5–50M)", "High (>$50M)"]
LOW_BUDGET_GENRES = {"Documentary", "Horror", "Mystery", "Romance", "Thriller", "Drama"}
MID_BUDGET_GENRES = {"Biography", "Comedy", "Crime", "Drama", "Family", "Music", "Sport"}
HIGH_BUDGET_GENRES = {"Action", "Adventure", "Animation", "Fantasy", "Sci-Fi"}
CHART_CONFIG = {"displayModeBar": True, "responsive": True}


st.set_page_config(
    page_title="Film Investment Advisor",
    layout="wide",
)


st.markdown(
    """
    <style>
        .stApp {
            background: #101114;
            color: #f4f2ea;
        }

        [data-testid="stSidebar"] {
            background: #18191d;
            border-right: 1px solid rgba(244, 242, 234, 0.10);
        }

        h1, h2, h3 {
            color: #f4f2ea;
            letter-spacing: 0;
        }

        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, rgba(52, 199, 166, 0.18), rgba(247, 129, 102, 0.12));
            border: 1px solid rgba(244, 242, 234, 0.12);
            border-radius: 8px;
            padding: 16px 18px;
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(244, 242, 234, 0.10);
            border-radius: 8px;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def clean_numeric_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in ["averageRating", "numVotes", "startYear"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def prepare_movies(movies: pd.DataFrame) -> pd.DataFrame:
    movies = clean_numeric_columns(movies)
    movies["genres"] = movies["genres"].astype("string")
    movies["decade"] = (movies["startYear"] // 10 * 10).astype("Int64")
    return movies


def filter_movies(
    movies: pd.DataFrame,
    selected_genres: list[str],
    minimum_votes: int,
    year_range: tuple[int, int],
) -> pd.DataFrame:
    genre_mask = movies["genres"].isin(selected_genres) if selected_genres else movies["genres"].notna()
    vote_mask = movies["numVotes"].ge(minimum_votes).fillna(False)
    year_mask = movies["startYear"].between(year_range[0], year_range[1]).fillna(False)
    return movies.loc[genre_mask & vote_mask & year_mask].copy()


def unique_movie_count(frame: pd.DataFrame) -> int:
    if frame.empty or "tconst" not in frame.columns:
        return 0
    return int(frame["tconst"].nunique())


def summarize_genres(movies: pd.DataFrame) -> pd.DataFrame:
    if movies.empty:
        return pd.DataFrame(columns=["genres", "avg_rating", "film_count", "avg_votes"])

    return (
        movies.dropna(subset=["genres"])
        .groupby("genres", as_index=False)
        .agg(
            avg_rating=("averageRating", "mean"),
            film_count=("tconst", "nunique"),
            avg_votes=("numVotes", "mean"),
        )
        .sort_values(["avg_rating", "film_count"], ascending=[False, False])
    )


def summarize_trends(movies: pd.DataFrame) -> pd.DataFrame:
    if movies.empty:
        return pd.DataFrame(columns=["decade", "genres", "avg_rating", "film_count"])

    return (
        movies.dropna(subset=["decade", "genres"])
        .groupby(["decade", "genres"], as_index=False)
        .agg(
            avg_rating=("averageRating", "mean"),
            film_count=("tconst", "nunique"),
        )
        .sort_values(["decade", "genres"])
    )


def rank_people(
    people: pd.DataFrame,
    movie_ids: pd.Series,
    role: str | None = None,
    minimum_films: int = 3,
    limit: int = 15,
) -> pd.DataFrame:
    columns = ["primaryName", "avg_rating", "film_count", "avg_votes"]
    if people.empty or movie_ids.empty:
        return pd.DataFrame(columns=columns)

    filtered = clean_numeric_columns(people)
    filtered = filtered.loc[filtered["tconst"].isin(movie_ids)].copy()
    if role is not None and "crew_role" in filtered.columns:
        filtered = filtered.loc[filtered["crew_role"] == role].copy()

    filtered = filtered.dropna(subset=["nconst", "primaryName", "averageRating"])
    if filtered.empty:
        return pd.DataFrame(columns=columns)

    dedupe_columns = ["nconst", "tconst"]
    if role is not None and "crew_role" in filtered.columns:
        dedupe_columns.append("crew_role")
    filtered = filtered.drop_duplicates(dedupe_columns)

    ranked = (
        filtered.groupby(["nconst", "primaryName"], as_index=False)
        .agg(
            avg_rating=("averageRating", "mean"),
            film_count=("tconst", "nunique"),
            avg_votes=("numVotes", "mean"),
        )
        .loc[lambda frame: frame["film_count"] >= minimum_films]
        .sort_values(["avg_rating", "film_count", "avg_votes"], ascending=[False, False, False])
        .head(limit)
    )
    return ranked[columns]


def budget_fit(genre: str, budget_tier: str) -> float:
    if budget_tier.startswith("Low"):
        if genre in LOW_BUDGET_GENRES:
            return 1.15
        if genre in HIGH_BUDGET_GENRES:
            return 0.88
        return 1.00

    if budget_tier.startswith("Mid"):
        if genre in MID_BUDGET_GENRES:
            return 1.12
        if genre in HIGH_BUDGET_GENRES or genre in LOW_BUDGET_GENRES:
            return 1.02
        return 1.00

    if genre in HIGH_BUDGET_GENRES:
        return 1.15
    if genre in LOW_BUDGET_GENRES:
        return 0.94
    return 1.00


def safe_max(series: pd.Series) -> float:
    value = float(series.max()) if not series.empty else 0.0
    return value if np.isfinite(value) and value > 0 else 1.0


def add_investment_score(genre_summary: pd.DataFrame, budget_tier: str) -> pd.DataFrame:
    scored = genre_summary.copy()
    if scored.empty:
        scored["investment_score"] = pd.Series(dtype="float")
        return scored

    vote_signal = np.log1p(scored["avg_votes"].fillna(0))
    count_signal = np.log1p(scored["film_count"].fillna(0))

    scored["budget_fit"] = scored["genres"].map(lambda genre: budget_fit(str(genre), budget_tier))
    scored["investment_score"] = (
        scored["avg_rating"].fillna(0)
        + (vote_signal / safe_max(vote_signal)) * 0.85
        + (count_signal / safe_max(count_signal)) * 0.45
    ) * scored["budget_fit"]

    return scored.sort_values(
        ["investment_score", "avg_rating", "film_count"],
        ascending=[False, False, False],
    )


def style_chart(fig, height: int = 420):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f4f2ea"},
        margin={"l": 20, "r": 18, "t": 42, "b": 30},
        legend_title_text="",
    )
    fig.update_xaxes(gridcolor="rgba(244,242,234,0.10)", zerolinecolor="rgba(244,242,234,0.18)")
    fig.update_yaxes(gridcolor="rgba(244,242,234,0.06)", zerolinecolor="rgba(244,242,234,0.18)")
    return fig


def rating_bar(data: pd.DataFrame, y_column: str, title: str):
    chart_data = data.sort_values("avg_rating", ascending=True)
    fig = px.bar(
        chart_data,
        x="avg_rating",
        y=y_column,
        orientation="h",
        color="film_count",
        color_continuous_scale=["#34c7a6", "#f2c14e", "#f78166"],
        text=chart_data["avg_rating"].round(2),
        title=title,
        labels={"avg_rating": "Average rating", "film_count": "Film count", y_column: ""},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, 10])
    return style_chart(fig, height=max(380, 28 * len(chart_data) + 100))


def count_bar(data: pd.DataFrame, title: str):
    chart_data = data.sort_values("film_count", ascending=True)
    fig = px.bar(
        chart_data,
        x="film_count",
        y="genres",
        orientation="h",
        color="avg_rating",
        color_continuous_scale=["#34c7a6", "#f2c14e", "#f78166"],
        text="film_count",
        title=title,
        labels={"film_count": "Film count", "avg_rating": "Average rating", "genres": ""},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    return style_chart(fig, height=max(380, 28 * len(chart_data) + 100))


def people_bar(data: pd.DataFrame, title: str):
    if data.empty:
        return None

    chart_data = data.sort_values("avg_rating", ascending=True)
    fig = px.bar(
        chart_data,
        x="avg_rating",
        y="primaryName",
        orientation="h",
        color="film_count",
        color_continuous_scale=["#34c7a6", "#f2c14e", "#f78166"],
        text=chart_data["avg_rating"].round(2),
        title=title,
        labels={"avg_rating": "Average rating", "film_count": "Film count", "primaryName": ""},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, 10])
    return style_chart(fig, height=520)


def display_table(frame: pd.DataFrame, columns: list[str]) -> None:
    table = frame.loc[:, columns].copy()
    for column in ["avg_rating", "avg_votes", "investment_score"]:
        if column in table.columns:
            table[column] = table[column].round(2)
    st.dataframe(table, use_container_width=True, hide_index=True)


def first_or_none(frame: pd.DataFrame) -> pd.Series | None:
    if frame.empty:
        return None
    return frame.iloc[0]


def build_summary_sentence(
    budget_tier: str,
    best_genre: pd.Series | None,
    top_director: pd.Series | None,
    top_actor: pd.Series | None,
    eligible_films: int,
) -> str:
    if best_genre is None:
        return "No recommendation is available for the current filters."

    tier_name = budget_tier.split(" ", 1)[0].lower()
    director = top_director["primaryName"] if top_director is not None else "a proven director"
    actor = top_actor["primaryName"] if top_actor is not None else "a proven lead performer"

    return (
        f"Back a {tier_name}-budget {best_genre['genres']} project with {director} behind the camera "
        f"and {actor} on screen; this filter set favors {int(best_genre['film_count']):,} comparable "
        f"films averaging {best_genre['avg_rating']:.2f}/10 from {eligible_films:,} eligible titles."
    )


def main() -> None:
    st.title("Film Investment Advisor")

    with st.spinner("Loading IMDb data..."):
        data = load_all_data()

    movies = prepare_movies(data["movies"])
    crew = data["crew"].copy()
    cast = data["cast"].copy()

    all_genres = sorted(movies["genres"].dropna().astype(str).unique().tolist())

    st.sidebar.header("Filters")
    selected_genres = st.sidebar.multiselect(
        "Genres",
        options=all_genres,
        default=all_genres,
    )
    minimum_votes = st.sidebar.slider(
        "Minimum votes",
        min_value=1_000,
        max_value=500_000,
        value=1_000,
        step=1_000,
    )
    year_range = st.sidebar.slider(
        "Decade range",
        min_value=1980,
        max_value=2024,
        value=(1980, 2024),
        step=1,
    )
    budget_tier = st.sidebar.radio(
        "Budget tier",
        options=BUDGET_TIERS,
        index=1,
    )

    filtered_movies = filter_movies(movies, selected_genres, minimum_votes, year_range)
    filtered_movie_ids = filtered_movies["tconst"].drop_duplicates()
    genre_summary = summarize_genres(filtered_movies)
    trend_summary = summarize_trends(filtered_movies)

    director_rankings = rank_people(crew, filtered_movie_ids, role="director")
    writer_rankings = rank_people(crew, filtered_movie_ids, role="writer")
    cast_rankings = rank_people(cast, filtered_movie_ids)

    metric_columns = st.columns(4)
    metric_columns[0].metric("Eligible Films", f"{unique_movie_count(filtered_movies):,}")
    metric_columns[1].metric("Genres", f"{filtered_movies['genres'].nunique():,}")
    metric_columns[2].metric("Avg Rating", f"{filtered_movies['averageRating'].mean():.2f}")
    metric_columns[3].metric("Avg Votes", f"{filtered_movies['numVotes'].mean():,.0f}")

    if filtered_movies.empty:
        st.warning("No films match the current filters.")
        return

    tabs = st.tabs(
        [
            "Genre Overview",
            "Trends Over Time",
            "Top Directors & Writers",
            "Top Cast",
            "Investment Recommendation",
        ]
    )

    with tabs[0]:
        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                rating_bar(genre_summary, "genres", "Average Rating by Genre"),
                use_container_width=True,
                config=CHART_CONFIG,
            )
        with right:
            st.plotly_chart(
                count_bar(genre_summary, "Film Count by Genre"),
                use_container_width=True,
                config=CHART_CONFIG,
            )
        display_table(genre_summary, ["genres", "avg_rating", "film_count", "avg_votes"])

    with tabs[1]:
        left, right = st.columns(2)
        with left:
            rating_trend = px.line(
                trend_summary,
                x="decade",
                y="avg_rating",
                color="genres",
                markers=True,
                title="Average Rating per Decade",
                labels={"decade": "Decade", "avg_rating": "Average rating", "genres": "Genre"},
            )
            rating_trend.update_yaxes(range=[0, 10])
            st.plotly_chart(style_chart(rating_trend), use_container_width=True, config=CHART_CONFIG)

        with right:
            count_trend = px.line(
                trend_summary,
                x="decade",
                y="film_count",
                color="genres",
                markers=True,
                title="Film Count per Decade",
                labels={"decade": "Decade", "film_count": "Film count", "genres": "Genre"},
            )
            st.plotly_chart(style_chart(count_trend), use_container_width=True, config=CHART_CONFIG)

        display_table(
            trend_summary.sort_values(["decade", "genres"]),
            ["decade", "genres", "avg_rating", "film_count"],
        )

    with tabs[2]:
        left, right = st.columns(2)
        with left:
            director_chart = people_bar(director_rankings, "Top Directors by Average Rating")
            if director_chart is not None:
                st.plotly_chart(director_chart, use_container_width=True, config=CHART_CONFIG)
                display_table(director_rankings, ["primaryName", "avg_rating", "film_count", "avg_votes"])
            else:
                st.info("No directors meet the current filters.")

        with right:
            writer_chart = people_bar(writer_rankings, "Top Writers by Average Rating")
            if writer_chart is not None:
                st.plotly_chart(writer_chart, use_container_width=True, config=CHART_CONFIG)
                display_table(writer_rankings, ["primaryName", "avg_rating", "film_count", "avg_votes"])
            else:
                st.info("No writers meet the current filters.")

    with tabs[3]:
        cast_chart = people_bar(cast_rankings, "Top Actors and Actresses by Average Rating")
        if cast_chart is not None:
            st.plotly_chart(cast_chart, use_container_width=True, config=CHART_CONFIG)
            display_table(cast_rankings, ["primaryName", "avg_rating", "film_count", "avg_votes"])
        else:
            st.info("No cast members meet the current filters.")

    with tabs[4]:
        scored_genres = add_investment_score(genre_summary, budget_tier)
        best_genre = first_or_none(scored_genres)
        top_director = first_or_none(director_rankings)
        top_actor = first_or_none(cast_rankings)

        with st.container(border=True):
            st.subheader("Investment Recommendation")
            recommendation_columns = st.columns(4)
            recommendation_columns[0].metric(
                "Best Genre",
                best_genre["genres"] if best_genre is not None else "N/A",
                f"{best_genre['avg_rating']:.2f}/10" if best_genre is not None else None,
            )
            recommendation_columns[1].metric(
                "Top Director",
                top_director["primaryName"] if top_director is not None else "N/A",
                f"{int(top_director['film_count'])} films" if top_director is not None else None,
            )
            recommendation_columns[2].metric(
                "Top Actor",
                top_actor["primaryName"] if top_actor is not None else "N/A",
                f"{int(top_actor['film_count'])} films" if top_actor is not None else None,
            )
            recommendation_columns[3].metric(
                "Budget Tier",
                budget_tier.split(" ", 1)[0],
                f"{unique_movie_count(filtered_movies):,} films",
            )

            st.success(
                build_summary_sentence(
                    budget_tier,
                    best_genre,
                    top_director,
                    top_actor,
                    unique_movie_count(filtered_movies),
                )
            )

        if not scored_genres.empty:
            display_table(
                scored_genres.head(10),
                ["genres", "investment_score", "avg_rating", "film_count", "avg_votes"],
            )


if __name__ == "__main__":
    main()
