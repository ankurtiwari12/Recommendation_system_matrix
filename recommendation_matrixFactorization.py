"""
Pure from-scratch implementation of the basic *biased* matrix factorization
model from the Netflix paper, without using any recommender libraries.

We implement exactly Equation (4) and (5) from:

Y. Koren, R. Bell, C. Volinsky,
"Matrix Factorization Techniques for Recommender Systems",
IEEE Computer, 2009.

Prediction rule (Eq. 4):
    r_hat_ui = mu + b_u + b_i + q_i^T p_u

Learning objective (Eq. 5), over known ratings K:

    sum_{(u,i) in K} (r_ui - mu - b_u - b_i - p_u^T q_i)^2
    + lambda * ( ||p_u||^2 + ||q_i||^2 + b_u^2 + b_i^2 )

We minimize this with stochastic gradient descent (SGD) exactly as in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Union

import math
import random

import numpy as np


UserID = Union[int, str]
ItemID = Union[int, str]
RatingTriplet = Tuple[UserID, ItemID, float]


@dataclass
class PaperMFConfig:
    """Hyperparameters that correspond to the symbols in the paper."""

    n_factors: int = 40   # f  (dimensionality of latent factors)
    n_epochs: int = 20    # number of full passes over the data
    lr: float = 0.005     # gamma (learning rate)
    reg: float = 0.02     # lambda (regularization strength)
    init_std: float = 0.1 # std dev for N(0, init_std^2) initialization
    shuffle: bool = True
    random_seed: Optional[int] = 42


class PaperBiasedMF:
    """
    Basic biased matrix factorization model as in Koren et al. (2009).

    r_hat_ui = mu + b_u + b_i + q_i^T p_u

    where:
        mu: global average rating
        b_u: user bias
        b_i: item bias
        p_u in R^f: user factors
        q_i in R^f: item factors
    """

    def __init__(self, config: Optional[PaperMFConfig] = None) -> None:
        self.config = config or PaperMFConfig()

        # ID <-> index mappings
        self.user_to_index: Dict[UserID, int] = {}
        self.item_to_index: Dict[ItemID, int] = {}
        self.index_to_user: List[UserID] = []
        self.index_to_item: List[ItemID] = []

        # Parameters (initialized in _init_params)
        self.mu: float = 0.0
        self.bu: Optional[np.ndarray] = None
        self.bi: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None  # user factors (n_users, f)
        self.Q: Optional[np.ndarray] = None  # item factors (n_items, f)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, ratings: Iterable[RatingTriplet]) -> "PaperBiasedMF":
        """
        Fit model parameters (mu, b_u, b_i, P, Q) on observed ratings.
        """
        ratings_list = list(ratings)
        if not ratings_list:
            raise ValueError("No ratings provided.")

        # Build mappings from raw IDs to contiguous indices
        self._build_mappings(ratings_list)

        # Convert to index-based triples
        idx_ratings: List[Tuple[int, int, float]] = [
            (self.user_to_index[u], self.item_to_index[i], float(r))
            for (u, i, r) in ratings_list
        ]

        # Initialize parameters from data
        self._init_params(idx_ratings)

        # Fix RNG seeds for reproducibility
        if self.config.random_seed is not None:
            random.seed(self.config.random_seed)
            np.random.seed(self.config.random_seed)

        # Stochastic gradient descent, as in Funk / Koren
        for epoch in range(self.config.n_epochs):
            if self.config.shuffle:
                random.shuffle(idx_ratings)
            self._sgd_epoch(idx_ratings)

        return self

    def predict(self, user_id: UserID, item_id: ItemID) -> float:
        """
        Predict rating for an arbitrary user–item pair.
        Unknown users/items fall back to biases that exist.
        """
        if self.bu is None or self.bi is None or self.P is None or self.Q is None:
            raise RuntimeError("Model not fitted.")

        # Start with global average
        pred = self.mu

        u_idx = self.user_to_index.get(user_id)
        i_idx = self.item_to_index.get(item_id)

        if u_idx is not None:
            pred += self.bu[u_idx]
        if i_idx is not None:
            pred += self.bi[i_idx]
        if u_idx is not None and i_idx is not None:
            pred += float(np.dot(self.P[u_idx], self.Q[i_idx]))

        # Clamp to [1, 5] as in typical MovieLens scale
        pred = max(1.0, min(5.0, pred))
        return pred

    def recommend_for_user(
        self,
        user_id: UserID,
        known_items: Optional[Iterable[ItemID]] = None,
        top_k: int = 10,
    ) -> List[Tuple[ItemID, float]]:
        """
        Recommend top_k items not in known_items for a given user.
        """
        if self.P is None or self.Q is None or self.bu is None or self.bi is None:
            raise RuntimeError("Model not fitted.")

        if user_id not in self.user_to_index:
            raise ValueError(f"Unknown user_id {user_id!r}")

        u_idx = self.user_to_index[user_id]
        user_vec = self.P[u_idx]
        user_bias = self.bu[u_idx]
        known_set = set(known_items or [])

        scores: List[Tuple[ItemID, float]] = []
        for i_idx, item_id in enumerate(self.index_to_item):
            if item_id in known_set:
                continue
            pred = (
                self.mu
                + user_bias
                + self.bi[i_idx]
                + float(np.dot(user_vec, self.Q[i_idx]))
            )
            pred = max(1.0, min(5.0, pred))
            scores.append((item_id, pred))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def rmse(self, ratings: Iterable[RatingTriplet]) -> float:
        """Compute RMSE on a given set of ratings."""
        se = 0.0
        n = 0
        for u, i, r in ratings:
            pred = self.predict(u, i)
            se += (r - pred) ** 2
            n += 1
        if n == 0:
            raise ValueError("No ratings given for RMSE.")
        return math.sqrt(se / n)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_mappings(self, ratings: List[RatingTriplet]) -> None:
        users = [u for (u, _, _) in ratings]
        items = [i for (_, i, _) in ratings]

        unique_users = sorted(set(users), key=str)
        unique_items = sorted(set(items), key=str)

        self.user_to_index = {u: idx for idx, u in enumerate(unique_users)}
        self.item_to_index = {i: idx for idx, i in enumerate(unique_items)}
        self.index_to_user = unique_users
        self.index_to_item = unique_items

    def _init_params(self, idx_ratings: List[Tuple[int, int, float]]) -> None:
        n_users = len(self.user_to_index)
        n_items = len(self.item_to_index)
        f = self.config.n_factors

        # Global mean mu (average of all observed ratings)
        self.mu = float(np.mean([r for (_, _, r) in idx_ratings]))

        # Biases initialised to zero
        self.bu = np.zeros(n_users, dtype=np.float32)
        self.bi = np.zeros(n_items, dtype=np.float32)

        # Latent factor matrices P (users) and Q (items)
        self.P = np.random.normal(0.0, self.config.init_std, size=(n_users, f)).astype(
            np.float32
        )
        self.Q = np.random.normal(0.0, self.config.init_std, size=(n_items, f)).astype(
            np.float32
        )

    def _sgd_epoch(self, idx_ratings: List[Tuple[int, int, float]]) -> None:
        lr = self.config.lr
        reg = self.config.reg

        for u_idx, i_idx, r_ui in idx_ratings:
            # Current prediction r_hat_ui = mu + b_u + b_i + p_u^T q_i
            pred = (
                self.mu
                + self.bu[u_idx]
                + self.bi[i_idx]
                + float(np.dot(self.P[u_idx], self.Q[i_idx]))
            )
            err = r_ui - pred

            # Cache current factor vectors for symmetric update
            p_u = self.P[u_idx].copy()
            q_i = self.Q[i_idx].copy()

            # Gradients (directly from derivative of Eq. 5)
            # b_u <- b_u + lr * (err - reg * b_u)
            # b_i <- b_i + lr * (err - reg * b_i)
            self.bu[u_idx] += lr * (err - reg * self.bu[u_idx])
            self.bi[i_idx] += lr * (err - reg * self.bi[i_idx])

            # p_u <- p_u + lr * (err * q_i - reg * p_u)
            # q_i <- q_i + lr * (err * p_u - reg * q_i)
            self.P[u_idx] += lr * (err * q_i - reg * p_u)
            self.Q[i_idx] += lr * (err * p_u - reg * q_i)


# ----------------------------------------------------------------------
# Simple MovieLens-100K training script using this from-scratch model
# ----------------------------------------------------------------------

def _load_movielens_100k_ratings(path: str) -> List[RatingTriplet]:
    """
    u.data format (tab-separated):
        user_id \\t item_id \\t rating \\t timestamp
    """
    ratings: List[RatingTriplet] = []
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            user_id, item_id, rating = parts[0], parts[1], parts[2]
            ratings.append((user_id, item_id, float(rating)))
    return ratings


def _load_movielens_100k_items(path: str) -> Dict[str, str]:
    """
    u.item format (pipe-separated):
        movie_id | movie_title | release_date | ...
    """
    id_to_title: Dict[str, str] = {}
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 2:
                continue
            movie_id, title = parts[0], parts[1]
            id_to_title[movie_id] = title
    return id_to_title


def _train_test_split(
    ratings: List[RatingTriplet],
    test_ratio: float = 0.2,
    seed: int = 0,
) -> Tuple[List[RatingTriplet], List[RatingTriplet]]:
    """
    Randomly split ratings into train and test sets.
    """
    rng = random.Random(seed)
    shuffled = ratings.copy()
    rng.shuffle(shuffled)
    n_test = int(len(shuffled) * test_ratio)
    test = shuffled[:n_test]
    train = shuffled[n_test:]
    return train, test


def main() -> None:
    """
    Train the from-scratch biased MF model on MovieLens 100K and
    print top recommendations for an example user.
    """
    # Update these paths to where your ml-100k files are located.
    ratings_path = r"C:\Users\ankur\Downloads\recommender_system\ml-100k\ml-100k\u.data"
    items_path = r"C:\Users\ankur\Downloads\recommender_system\ml-100k\ml-100k\u.item"
    all_ratings = _load_movielens_100k_ratings(ratings_path)
    id_to_title = _load_movielens_100k_items(items_path)

    print(f"Loaded {len(all_ratings)} ratings")
    print(f"Loaded {len(id_to_title)} movie titles")

    # Train/test split
    train_ratings, test_ratings = _train_test_split(
        all_ratings, test_ratio=0.2, seed=0
    )
    print(f"Train size: {len(train_ratings)}, Test size: {len(test_ratings)}")

    config = PaperMFConfig(
        n_factors=40,
        n_epochs=20,
        lr=0.007,
        reg=0.02,
        random_seed=0,
    )
    model = PaperBiasedMF(config)
    model.fit(train_ratings)

    print("Training RMSE:", model.rmse(train_ratings))
    print("Test RMSE:", model.rmse(test_ratings))

    test_user = train_ratings[0][0]
    print(f"\nTop 10 recommendations for user {test_user}:")
    recs = model.recommend_for_user(test_user, known_items=None, top_k=10)
    for movie_id, score in recs:
        title = id_to_title.get(str(movie_id), f"Movie {movie_id}")
        print(f"  {movie_id} - {title}: {score:.3f}")


if __name__ == "__main__":
    main()

