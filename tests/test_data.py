"""Tests for ingestion, validation and preprocessing."""

import hashlib
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from pipeline import data_ingestion
from pipeline.data_ingestion import (
    compute_sha256,
    fetch_movielens,
    ingest_ratings,
    load_data,
    load_ratings,
    split_ratings,
    write_atomic,
)
from pipeline.exceptions import DataIngestionError, DataValidationError
from pipeline.preprocessing import clean_ratings, load_split, preprocess_data, save_split
from pipeline.validation import validate_ratings


class TestDownload:
    @pytest.fixture
    def archive(self, monkeypatch):
        """A small archive that takes the place of the real download."""
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            z.writestr("ml-100k/u.data", "196\t242\t3\t881250949\n")
        content = buffer.getvalue()
        monkeypatch.setattr(data_ingestion, "DATASET_ZIP_MD5", hashlib.md5(content).hexdigest())
        monkeypatch.setattr(data_ingestion.time, "sleep", lambda seconds: None)
        return content

    def test_retries_then_succeeds(self, archive, monkeypatch, tmp_path):
        answers = [OSError("timeout"), io.BytesIO(b"damaged"), io.BytesIO(archive)]

        def urlopen(url, timeout):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(data_ingestion.urllib.request, "urlopen", urlopen)
        assert load_ratings(fetch_movielens(tmp_path)).iloc[0]["user_id"] == "196"
        assert answers == []

    def test_gives_up_with_clear_error(self, archive, monkeypatch, tmp_path):
        calls = []

        def urlopen(url, timeout):
            calls.append(url)
            raise OSError("no network")

        monkeypatch.setattr(data_ingestion.urllib.request, "urlopen", urlopen)
        with pytest.raises(DataIngestionError, match="after 3 attempts: no network"):
            fetch_movielens(tmp_path)
        assert len(calls) == 3

    def test_valid_file_is_not_downloaded_again(self, archive, monkeypatch, tmp_path):
        (tmp_path / "ml-100k.zip").write_bytes(archive)
        monkeypatch.setattr(
            data_ingestion.urllib.request, "urlopen", lambda *a, **k: pytest.fail("downloaded")
        )
        assert fetch_movielens(tmp_path).is_file()


class TestIngestion:
    def test_ids_are_strings(self, tmp_path):
        path = tmp_path / "u.data"
        path.write_text("196\t242\t3\t881250949\n007\t1\t5\t881250950\n")
        loaded = load_ratings(path)
        assert loaded["user_id"].tolist() == ["196", "007"]
        assert loaded["rating"].tolist() == [3, 5]

    def test_missing_file(self, tmp_path):
        with pytest.raises(DataIngestionError, match="not found"):
            ingest_ratings(tmp_path / "missing.csv")

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.csv"
        path.touch()
        with pytest.raises(DataIngestionError, match="Could not read"):
            load_ratings(path)

    def test_copy_has_the_same_content(self, ratings, tmp_path):
        source = tmp_path / "new.csv"
        ratings.to_csv(source, index=False)
        copy = ingest_ratings(source, tmp_path / "run")
        assert copy != source
        assert compute_sha256(copy) == compute_sha256(source)

    def test_failed_write_keeps_old_file(self, tmp_path, monkeypatch):
        path = write_atomic(tmp_path / "file", b"old")

        def fail(*args):
            raise OSError("disk full")

        monkeypatch.setattr(data_ingestion.os, "replace", fail)
        with pytest.raises(OSError):
            write_atomic(path, b"new")
        assert path.read_bytes() == b"old"
        assert list(tmp_path.iterdir()) == [path]

    def test_unknown_dataset(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_data("ml-1m")


class TestValidation:
    def test_valid_data(self, ratings):
        report = validate_ratings(ratings)
        assert report["n_ratings"] == len(ratings)
        assert report["n_users"] == 40

    @pytest.mark.parametrize("column", ["user_id", "movie_id", "rating"])
    def test_missing_column(self, ratings, column):
        with pytest.raises(DataValidationError, match=f"Missing columns: {column}"):
            validate_ratings(ratings.drop(columns=column))

    @pytest.mark.parametrize("column", ["user_id", "movie_id", "rating"])
    def test_null_value(self, ratings, column):
        ratings.loc[3, column] = np.nan
        with pytest.raises(DataValidationError, match="empty"):
            validate_ratings(ratings)

    @pytest.mark.parametrize("rating", [0, 6, -1, 5.5, float("inf")])
    def test_rating_out_of_range(self, ratings, rating):
        ratings.loc[3, "rating"] = rating
        with pytest.raises(DataValidationError, match="1 ratings outside 1-5"):
            validate_ratings(ratings)

    def test_blank_id(self, ratings):
        ratings.loc[3, "user_id"] = "  "
        with pytest.raises(DataValidationError, match="1 empty values in user_id"):
            validate_ratings(ratings)

    def test_integer_ids(self, ratings):
        ratings["user_id"] = ratings["user_id"].astype(int)
        with pytest.raises(DataValidationError, match="not strings"):
            validate_ratings(ratings)

    def test_repeated_pair(self, ratings):
        repeated = ratings.iloc[[0]].assign(user_id=ratings.loc[0, "user_id"] + " ")
        with pytest.raises(DataValidationError, match="1 repeated"):
            validate_ratings(pd.concat([ratings, repeated], ignore_index=True))

    def test_too_few_rows(self, ratings):
        with pytest.raises(DataValidationError, match="Only 10 rows"):
            validate_ratings(ratings.head(10))

    def test_all_problems_are_reported(self, ratings):
        ratings.loc[0, "rating"] = 9
        ratings.loc[1, "movie_id"] = None
        with pytest.raises(DataValidationError, match="movie_id.*outside"):
            validate_ratings(ratings)

    def test_text_rating_in_file(self, ratings, tmp_path):
        ratings["rating"] = ratings["rating"].astype(object)
        ratings.loc[0, "rating"] = "good"
        ratings.to_csv(tmp_path / "bad.csv", index=False)
        with pytest.raises(DataValidationError, match="not a number"):
            validate_ratings(load_ratings(tmp_path / "bad.csv"))


class TestPreprocessing:
    def test_same_seed_same_split(self, ratings):
        first, second = split_ratings(ratings), split_ratings(ratings)
        pd.testing.assert_frame_equal(first[0], second[0])
        pd.testing.assert_frame_equal(first[1], second[1])

    def test_other_seed_other_split(self, ratings):
        assert not split_ratings(ratings)[1].equals(split_ratings(ratings, random_state=1)[1])

    def test_split_is_80_20_without_overlap(self, ratings):
        train, test = split_ratings(ratings)
        assert len(test) == pytest.approx(0.2 * len(ratings), abs=1)
        together = pd.concat([train, test])
        assert len(together) == len(ratings)
        assert not together.duplicated(["user_id", "movie_id"]).any()

    def test_row_order_of_the_file_does_not_matter(self, ratings):
        shuffled = ratings.sample(frac=1, random_state=3)
        pd.testing.assert_frame_equal(clean_ratings(ratings), clean_ratings(shuffled))

    def test_saved_split_equals_split_in_memory(self, ratings, split, tmp_path):
        """The DAG (files) and the scripts (memory) must train on identical data."""
        trainset, testset = load_split(save_split(ratings, tmp_path))
        assert trainset.build_testset() == split[0].build_testset()
        assert testset == split[1]

    def test_unusable_data_stops_the_pipeline(self, split):
        with pytest.raises(DataValidationError, match="Too few test ratings"):
            preprocess_data(split[0], split[1][:3])
