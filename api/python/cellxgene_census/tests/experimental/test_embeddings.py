import json
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import requests_mock as rm
import tiledbsoma as soma

import cellxgene_census
from cellxgene_census.experimental import (
    _embedding,
    get_all_available_embeddings,
    get_all_census_versions_with_embedding,
    get_embedding,
    get_embedding_metadata_by_name,
)
from cellxgene_census.experimental._embedding import CELL_CENSUS_EMBEDDINGS_MANIFEST_URL


def test_get_embedding_repeated_joinids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    census_uri = str(tmp_path / "census")
    with soma.Collection.create(census_uri) as census:
        experiment = census.add_new_collection("census_data").add_new_collection("homo_sapiens", soma.Experiment)
        experiment.add_new_collection("ms").add_new_collection("RNA", soma.Measurement)
    monkeypatch.setattr(_embedding, "open_soma", lambda **_: soma.Collection.open(census_uri))
    monkeypatch.setattr(_embedding, "get_census_version_directory", lambda: {"test": {}})

    embedding_uri = str(tmp_path / "embedding")
    with soma.SparseNDArray.create(embedding_uri, type=pa.float32(), shape=(5, 2)) as embedding:
        embedding.metadata["CxG_embedding_info"] = json.dumps(
            {"census_version": "test", "experiment_name": "homo_sapiens", "measurement_name": "RNA"}
        )
        embedding.write(
            pa.table(
                {
                    "soma_dim_0": pa.array([1, 1, 4, 4], type=pa.int64()),
                    "soma_dim_1": pa.array([0, 1, 0, 1], type=pa.int64()),
                    "soma_data": pa.array([1.0, 2.0, 3.0, 4.0], type=pa.float32()),
                }
            )
        )

    result = get_embedding("test", embedding_uri, np.array([4, 3, 1, 4, 3], dtype=np.int64))
    np.testing.assert_array_equal(result, [[3, 4], [np.nan, np.nan], [1, 2], [3, 4], [np.nan, np.nan]])


def test_get_embedding_metadata_by_name(requests_mock: rm.Mocker) -> None:
    mock_embeddings = {
        "embedding-id-1": {
            "id": "embedding-id-1",
            "embedding_name": "emb_1",
            "title": "Embedding 1",
            "description": "First embedding",
            "experiment_name": "homo_sapiens",
            "data_type": "obs_embedding",
            "census_version": "2023-12-15",
            "submission_date": "2023-11-15",
        },
        "embedding-id-2": {
            "id": "embedding-id-2",
            "embedding_name": "emb_1",
            "title": "Embedding 2",
            "description": "Second embedding",
            "experiment_name": "homo_sapiens",
            "data_type": "obs_embedding",
            "census_version": "2023-12-15",
            "submission_date": "2023-12-31",
        },
        "embedding-id-3": {
            "id": "embedding-id-3",
            "embedding_name": "emb_3",
            "title": "Embedding 3",
            "description": "Third embedding",
            "experiment_name": "homo_sapiens",
            "data_type": "obs_embedding",
            "census_version": "2023-12-15",
            "submission_date": "2023-11-15",
        },
    }
    requests_mock.real_http = True
    requests_mock.get(CELL_CENSUS_EMBEDDINGS_MANIFEST_URL, json=mock_embeddings)

    embedding = get_embedding_metadata_by_name(
        "emb_1", organism="homo_sapiens", census_version="2023-12-15", embedding_type="obs_embedding"
    )
    assert embedding is not None
    assert embedding["id"] == "embedding-id-2"  # most recent version
    assert embedding == mock_embeddings["embedding-id-2"]

    embedding = get_embedding_metadata_by_name(
        "emb_3", organism="homo_sapiens", census_version="2023-12-15", embedding_type="obs_embedding"
    )
    assert embedding is not None
    assert embedding["id"] == "embedding-id-3"
    assert embedding == mock_embeddings["embedding-id-3"]

    with pytest.raises(ValueError):
        get_embedding_metadata_by_name(
            "emb_2", organism="homo_sapiens", census_version="2023-12-15", embedding_type="obs_embedding"
        )
        get_embedding_metadata_by_name(
            "emb_1", organism="mus_musculus", census_version="2023-12-15", embedding_type="obs_embedding"
        )
        get_embedding_metadata_by_name(
            "emb_1", organism="homo_sapiens", census_version="2023-10-15", embedding_type="obs_embedding"
        )
        get_embedding_metadata_by_name(
            "emb_1", organism="mus_musculus", census_version="2023-12-15", embedding_type="var_embedding"
        )


def test_get_embedding_by_name_w_version_aliases() -> None:
    """https://github.com/chanzuckerberg/cellxgene-census/issues/1202"""
    # Only testing "stable" as "latest" doesn't have embeddings
    version = "stable"
    resolved_version = cellxgene_census.get_census_version_description(version)["release_build"]

    metadata = get_all_available_embeddings(version)[0]

    _get_metadata = partial(
        get_embedding_metadata_by_name,
        embedding_name=metadata["embedding_name"],
        organism=metadata["experiment_name"],
        embedding_type=metadata["data_type"],
    )

    w_alias = _get_metadata(census_version=version)
    w_resolved = _get_metadata(census_version=resolved_version)

    assert w_resolved == w_alias
    assert metadata == w_alias


def test_get_all_available_embeddings(requests_mock: rm.Mocker) -> None:
    mock_embeddings = {
        "embedding-id-1": {
            "id": "embedding-id-1",
            "embedding_name": "emb_1",
            "title": "Embedding 1",
            "description": "First embedding",
            "experiment_name": "homo_sapiens",
            "measurement_name": "RNA",
            "n_embeddings": 1000,
            "n_features": 200,
            "data_type": "obs_embedding",
            "census_version": "2023-12-15",
        },
        "embedding-id-2": {
            "id": "embedding-id-2",
            "embedding_name": "emb_2",
            "title": "Embedding 2",
            "description": "Second embedding",
            "experiment_name": "homo_sapiens",
            "measurement_name": "RNA",
            "n_embeddings": 1000,
            "n_features": 200,
            "data_type": "obs_embedding",
            "census_version": "2023-12-15",
        },
    }
    requests_mock.real_http = True
    requests_mock.get(CELL_CENSUS_EMBEDDINGS_MANIFEST_URL, json=mock_embeddings)

    embeddings = get_all_available_embeddings("2023-12-15")
    assert embeddings is not None
    assert len(embeddings) == 2

    # Query for a version of the census that doesn't have embeddings
    embeddings = get_all_available_embeddings("2023-05-15")
    assert len(embeddings) == 0


def test_get_all_census_versions_with_embedding(requests_mock: rm.Mocker) -> None:
    mock_embeddings = {
        "embedding-id-1": {
            "id": "embedding-id-1",
            "embedding_name": "emb_1",
            "title": "Embedding 1",
            "description": "First embedding",
            "experiment_name": "homo_sapiens",
            "data_type": "obs_embedding",
            "census_version": "2023-12-15",
        },
        "embedding-id-2": {
            "id": "embedding-id-2",
            "embedding_name": "emb_1",
            "title": "Embedding 2",
            "description": "Second embedding",
            "experiment_name": "homo_sapiens",
            "data_type": "obs_embedding",
            "census_version": "2023-12-15",
        },
        "embedding-id-3": {
            "id": "embedding-id-3",
            "embedding_name": "emb_1",
            "title": "Embedding 3",
            "description": "Third embedding",
            "experiment_name": "mus_musculus",
            "data_type": "obs_embedding",
            "census_version": "2023-12-15",
        },
        "embedding-id-4": {
            "id": "embedding-id-4",
            "embedding_name": "emb_1",
            "title": "Embedding 4",
            "description": "Fourth embedding",
            "experiment_name": "mus_musculus",
            "data_type": "obs_embedding",
            "census_version": "2024-01-01",
        },
        "embedding-id-5": {
            "id": "embedding-id-5",
            "embedding_name": "emb_2",
            "title": "Embedding 5",
            "description": "Fifth embedding",
            "experiment_name": "mus_musculus",
            "data_type": "var_embedding",
            "census_version": "2023-12-15",
        },
    }
    requests_mock.real_http = True
    requests_mock.get(CELL_CENSUS_EMBEDDINGS_MANIFEST_URL, json=mock_embeddings)

    versions = get_all_census_versions_with_embedding("emb_1", organism="homo_sapiens", embedding_type="obs_embedding")
    assert versions == ["2023-12-15"]

    versions = get_all_census_versions_with_embedding("emb_1", organism="mus_musculus", embedding_type="obs_embedding")
    assert versions == ["2023-12-15", "2024-01-01"]

    versions = get_all_census_versions_with_embedding("emb_1", organism="mus_musculus", embedding_type="var_embedding")
    assert versions == []

    versions = get_all_census_versions_with_embedding("emb_2", organism="mus_musculus", embedding_type="var_embedding")
    assert versions == ["2023-12-15"]


@pytest.mark.parametrize("version", ["stable", "latest"])
def test_get_all_available_embeddings_w_version_aliases(version: str) -> None:
    """https://github.com/chanzuckerberg/cellxgene-census/issues/1202"""
    resolved_version = cellxgene_census.get_census_version_description(version)["release_build"]

    assert get_all_available_embeddings(version) == get_all_available_embeddings(resolved_version)


def test_get_all_available_embeddings_non_existing_version() -> None:
    false_version = "not a real version"

    with pytest.raises(ValueError, match=f"Unable to locate Census version: {false_version}"):
        get_all_available_embeddings(false_version)
