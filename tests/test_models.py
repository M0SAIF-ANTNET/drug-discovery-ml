"""Tests for the model zoo and the tuning helpers."""
from __future__ import annotations

import numpy as np
import pytest

from src.training.model_zoo import (
    build_matrix,
    build_pipeline,
    build_preprocessor,
    describe_specs,
    model_specs,
    positive_scores,
)
from src.training.tune_models import jsonable, stratified_subsample

N_FP, N_DESC = 16, 3


def toy_data(n: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    fp = (rng.random((n, N_FP)) < 0.3).astype(np.uint8)
    desc = rng.normal(size=(n, N_DESC)).astype(np.float32)
    desc[::17, 0] = np.nan  # a few missing descriptors, as RDKit produces
    y = (fp[:, 0] | fp[:, 1]).astype(int)
    return build_matrix(fp, desc), y


def test_matrix_is_float32_and_stacked():
    X, _ = toy_data()
    assert X.shape == (60, N_FP + N_DESC)
    assert X.dtype == np.float32


def test_preprocessor_imputes_and_scales_descriptors():
    X, _ = toy_data()
    preprocessor = build_preprocessor(N_FP, N_DESC)
    transformed = preprocessor.fit_transform(X)
    assert not np.isnan(transformed).any(), "imputer left NaN behind"
    descriptor_block = transformed[:, N_FP:]
    assert np.allclose(descriptor_block.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(descriptor_block.std(axis=0), 1.0, atol=1e-3)


def test_fingerprint_block_is_not_scaled():
    X, _ = toy_data()
    preprocessor = build_preprocessor(N_FP, N_DESC)
    transformed = preprocessor.fit_transform(X)
    assert set(np.unique(transformed[:, :N_FP])) <= {0.0, 1.0}


def test_fp_only_mode_drops_descriptors():
    X, _ = toy_data()
    transformed = build_preprocessor(N_FP, N_DESC, mode="fp_only").fit_transform(X)
    assert transformed.shape[1] == N_FP


@pytest.mark.parametrize("name", sorted(model_specs().keys()))
def test_every_model_in_the_zoo_fits_and_scores(name):
    X, y = toy_data()
    spec = model_specs()[name]
    pipeline = build_pipeline(name, spec, N_FP, N_DESC)
    pipeline.fit(X[:40], y[:40])
    scores = positive_scores(pipeline, X[40:])
    assert scores.shape == (20,)
    assert np.isfinite(scores).all()


def test_specs_declare_a_grid_for_every_model():
    for name, spec in model_specs().items():
        assert spec["grid"], f"{name} has no hyperparameter grid"
        assert spec["cv_folds"] >= 3


def test_describe_specs_counts_the_grid():
    rows = {row["model"]: row for row in describe_specs(model_specs())}
    assert rows["logistic_regression"]["grid_size"] == 4
    assert rows["naive_bayes"]["grid_size"] == 3


def test_stratified_subsample_keeps_both_classes():
    X, y = toy_data(n=200)
    indices = np.arange(200)
    chosen = stratified_subsample(indices, y, cap=50, seed=1)
    assert len(chosen) <= 50
    assert set(np.unique(y[chosen])) == {0, 1}


def test_stratified_subsample_is_a_noop_below_the_cap():
    X, y = toy_data(n=40)
    indices = np.arange(40)
    assert np.array_equal(stratified_subsample(indices, y, cap=100), indices)


def test_jsonable_handles_numpy_scalars():
    payload = jsonable({"a": np.float64(0.5), "b": np.int64(3), "c": np.array([1, 2])})
    assert payload == {"a": 0.5, "b": 3, "c": [1, 2]}
