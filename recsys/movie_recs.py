from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent / "datasets"


class MovieRecs:
    def __init__(self, folder=HERE, like_threshold=4.0):
        self.catalog = pd.read_csv(folder / "movies.csv")
        self.votes = pd.read_csv(folder / "ratings.csv")
        self.like_threshold = like_threshold

        self.movie_ids = self.catalog["movieId"].to_numpy()
        self.movie_pos = {mid: i for i, mid in enumerate(self.movie_ids)}
        self.user_ids = np.sort(self.votes["userId"].unique())
        self.user_pos = {uid: i for i, uid in enumerate(self.user_ids)}

        self._build_rating_grid()
        self._build_movie_features()
        self._build_quality_scores()
        self._build_user_similarity()

    def _build_rating_grid(self):
        """users x movies array; NaN where a user has not rated a movie."""
        grid = np.full((len(self.user_ids), len(self.movie_ids)), np.nan)
        rows = self.votes["userId"].map(self.user_pos).to_numpy()
        cols = self.votes["movieId"].map(self.movie_pos).to_numpy()
        grid[rows, cols] = self.votes["rating"].to_numpy()
        self.grid = grid
        self.seen = ~np.isnan(grid)
        self.user_avg = np.nanmean(grid, axis=1)
        self.adjusted = np.where(self.seen, grid - self.user_avg[:, None], 0.0)
        self.votes_per_movie = self.seen.sum(axis=0)

    def _build_movie_features(self):
        """One-hot genres + a release-decade bucket, rows normalised to length 1."""
        genre_lists = self.catalog["genres"].fillna("").str.split("|")
        all_genres = sorted({g for gl in genre_lists for g in gl if g and g != "(no genres listed)"})
        genre_mat = np.array([[g in gl for g in all_genres] for gl in genre_lists], dtype=float)

        years = self.catalog["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
        decades = (years // 10 * 10).fillna(-1).astype(int)
        decade_mat = pd.get_dummies(decades).to_numpy(dtype=float) * 0.5   # weaker than genre

        feats = np.hstack([genre_mat, decade_mat])
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        self.features = feats / np.where(norms == 0, 1, norms)
        self.genre_sets = [set(gl) - {""} for gl in genre_lists]

    def _build_quality_scores(self):
        """Share of 'likes' (rating >= threshold) with a +2/+4 smoothing (Laplace-style).
        A movie with 1 like out of 1 vote gets 3/5 = 0.6, not a perfect 1.0."""
        likes = np.nansum(self.grid >= self.like_threshold, axis=0)
        self.quality = (likes + 2) / (self.votes_per_movie + 4)

    def _build_user_similarity(self):
        """Pearson-style similarity between users (cosine on adjusted ratings)."""
        norms = np.linalg.norm(self.adjusted, axis=1)
        norms[norms == 0] = 1
        unit = self.adjusted / norms[:, None]
        self.user_sim = unit @ unit.T
        np.fill_diagonal(self.user_sim, 0)

    def locate(self, name):
        """Title -> column position. Accepts exact title or the title without year."""
        wanted = name.strip().lower()
        titles = self.catalog["title"].str.lower()
        exact = np.flatnonzero(titles == wanted)
        if exact.size == 0:
            exact = np.flatnonzero(titles.str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True) == wanted)
        if exact.size == 0:
            raise KeyError(f"No movie called {name!r} in the catalog")
        return exact[0]

    def already_seen(self, user):
        if user not in self.user_pos:
            return np.zeros(len(self.movie_ids), dtype=bool)
        return self.seen[self.user_pos[user]]

    def present(self, scores, k, label, hide=None):
        """scores: one value per movie (NaN = not a candidate). Returns top-k as a table."""
        scores = np.asarray(scores, dtype=float).copy()
        if hide is not None:
            scores[hide] = np.nan
        valid = np.flatnonzero(~np.isnan(scores))
        best = valid[np.argsort(-scores[valid], kind="stable")][:k]
        table = self.catalog.iloc[best][["title", "genres"]].reset_index(drop=True)
        table.insert(0, "rank", range(1, len(best) + 1))
        table[label] = np.round(scores[best], 3)
        return table

    @staticmethod
    def to_unit_range(x):
        lo, hi = np.nanmin(x), np.nanmax(x)
        return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)

    def top_rated(self, k=10, user=None, min_votes=25):
        """Movies most often liked, among movies with enough votes."""
        scores = np.where(self.votes_per_movie >= min_votes, self.quality, np.nan)
        return self.present(scores, k, "like_rate", hide=self.already_seen(user))

    def genre_neighbours(self, name, k=10, user=None):
        """Same-genre rule: count shared genres, then prefer liked movies."""
        pos = self.locate(name)
        target = self.genre_sets[pos]
        shared = np.array([len(target & g) for g in self.genre_sets], dtype=float)
        scores = np.where(shared > 0, shared + self.quality, np.nan)
        hide = self.already_seen(user).copy()
        hide[pos] = True
        return self.present(scores, k, "shared_genres+like_rate", hide=hide)

    def co_watched(self, name, k=10, user=None, min_together=15):
        """'Viewers who liked X also liked': lift = P(like Y | like X) / P(like Y)."""
        pos = self.locate(name)
        likes = np.nan_to_num(self.grid) >= self.like_threshold
        fans = likes[:, pos]
        if fans.sum() == 0:
            return self.top_rated(k, user)
        together = likes[fans].sum(axis=0)
        base_rate = likes.mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lift = (together / fans.sum()) / base_rate
        lift[together < min_together] = np.nan
        hide = self.already_seen(user).copy()
        hide[pos] = True
        return self.present(lift, k, "lift", hide=hide)

    def content_scores(self, pos):
        return self.features @ self.features[pos]

    def by_content(self, name, k=10, user=None):
        """Cosine similarity on genre + decade features."""
        pos = self.locate(name)
        scores = self.content_scores(pos)
        hide = self.already_seen(user).copy()
        hide[pos] = True
        return self.present(scores, k, "content_sim", hide=hide)

    def by_similar_users(self, user, k=10, neighbours=25, min_raters=4):
        """User-based CF. Unknown user (cold start) -> top_rated."""
        if user not in self.user_pos:
            return self.top_rated(k)
        u = self.user_pos[user]
        sims = self.user_sim[u]
        peers = np.argsort(-sims)[:neighbours]
        peers = peers[sims[peers] > 0]
        if peers.size == 0:
            return self.top_rated(k, user)

        w = sims[peers]
        raters = self.seen[peers].sum(axis=0)
        estimate = self.user_avg[u] + (w @ self.adjusted[peers]) / (w.sum() + 1e-9)
        estimate = np.clip(estimate, 0.5, 5.0)
        estimate[raters < min_raters] = np.nan
        return self.present(estimate, k, "est_rating", hide=self.seen[u])

    def item_scores(self, pos, min_votes=20, shrink=25):
        """Adjusted-cosine similarity between one movie column and all others,
        shrunk towards 0 when the two movies have only a few raters in common."""
        cols = self.adjusted
        target = cols[:, pos]
        top = cols.T @ target
        bottom = np.linalg.norm(cols, axis=0) * np.linalg.norm(target)
        common = self.seen.T.astype(float) @ self.seen[:, pos]
        with np.errstate(divide="ignore", invalid="ignore"):
            sims = top / bottom * common / (common + shrink)
        sims[self.votes_per_movie < min_votes] = np.nan
        sims[pos] = np.nan
        return sims

    def by_similar_items(self, name, k=10, user=None):
        """Item-based CF. Movie nobody rated (cold item) -> by_content."""
        pos = self.locate(name)
        if self.votes_per_movie[pos] == 0:
            return self.by_content(name, k, user)
        return self.present(self.item_scores(pos), k, "item_sim", hide=self.already_seen(user))

    def blended(self, user, name, k=10, mix=(0.3, 0.4, 0.3)):
        """Hybrid: weighted sum of content, item-based and the user's own taste.
        Each part is scaled to 0..1 first. Missing parts get their weight moved to the others."""
        pos = self.locate(name)
        parts, weights = [], []

        parts.append(self.to_unit_range(self.content_scores(pos)))
        weights.append(mix[0])

        if self.votes_per_movie[pos] > 0:
            parts.append(np.nan_to_num(self.to_unit_range(self.item_scores(pos)), nan=0.0))
            weights.append(mix[1])

        if user in self.user_pos:
            liked = np.flatnonzero(self.grid[self.user_pos[user]] >= self.like_threshold)
            if liked.size:
                taste = self.features[liked].mean(axis=0)
                parts.append(self.to_unit_range(self.features @ taste))
                weights.append(mix[2])

        weights = np.array(weights) / sum(weights)
        scores = sum(w * p for w, p in zip(weights, parts))
        hide = self.already_seen(user).copy()
        hide[pos] = True
        return self.present(scores, k, "blend", hide=hide)


def show(heading, table):
    print("\n" + heading)
    print("-" * len(heading))
    print(table.to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.max_colwidth", 40)
    recs = MovieRecs()
    film, person, stranger = "Jumanji", 42, -7

    show("Top rated overall", recs.top_rated(k=8))
    show(f"Same genres as {film}", recs.genre_neighbours(film, k=8))
    show(f"People who liked {film} also liked", recs.co_watched(film, k=8))
    show(f"Content-based for {film}", recs.by_content(film, k=8))
    show(f"User-based for user {person}", recs.by_similar_users(person, k=8))
    show(f"User-based for unknown user {stranger} (falls back to top rated)", recs.by_similar_users(stranger, k=8))
    show(f"Item-based for {film}", recs.by_similar_items(film, k=8))
    show(f"Hybrid for user {person} watching {film}", recs.blended(person, film, k=8))
