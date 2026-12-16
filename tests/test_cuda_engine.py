import numpy as np
import pytest

from geneweaver.cuda_engine import (
    count_mismatches,
    count_mismatches_matrix,
    count_mismatches_matrix_shared,
)
def test_count_mismatches():
    guides = np.array(
        [[0, 1, 2, 3], [0, 0, 0, 0]],
        dtype=np.uint8
    )
    sites = np.array(
        [[0, 1, 2, 3], [1, 1, 0, 2]],
        dtype=np.uint8
    )

    result = count_mismatches(guides, sites)

    np.testing.assert_array_equal(result, [0, 3])


def test_multiple_guide_site_pairs():
    guides = np.array(
        [[0, 1, 2, 3], [0, 0, 0, 0], [1, 1, 1, 1]],
        dtype=np.uint8
    )
    sites = np.array(
        [[0, 1, 2, 3], [1, 1, 0, 2], [1, 1, 1, 0]],
        dtype=np.uint8
    )

    result = count_mismatches(guides, sites)

    np.testing.assert_array_equal(result, [0, 3, 1])


def test_empty_batch():
    guides = np.empty((0, 4), dtype=np.uint8)
    sites = np.empty((0, 4), dtype=np.uint8)

    result = count_mismatches(guides, sites)

    assert result.size == 0
    assert result.dtype == np.int32


def test_invalid_dimensions():
    guides = np.array([0, 1, 2, 3], dtype=np.uint8)
    sites = np.array([[0, 1, 2, 3]], dtype=np.uint8)

    with pytest.raises(ValueError, match="2D arrays"):
        count_mismatches(guides, sites)


def test_different_shapes():
    guides = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    sites = np.array([[0, 1, 2]], dtype=np.uint8)

    with pytest.raises(ValueError, match="same shape"):
        count_mismatches(guides, sites)


def test_empty_sequences():
    guides = np.empty((2, 0), dtype=np.uint8)
    sites = np.empty((2, 0), dtype=np.uint8)

    with pytest.raises(ValueError, match="cannot be empty"):
        count_mismatches(guides, sites)

def test_negative_dna_encoding():
    guides = np.array([[-1, 1, 2, 3]])
    sites = np.array([[0, 1, 2, 3]])

    with pytest.raises(ValueError, match="between 0 and 4"):
        count_mismatches(guides, sites)


def test_encoding_above_four():
    guides = np.array([[0, 1, 2, 5]])
    sites = np.array([[0, 1, 2, 3]])

    with pytest.raises(ValueError, match="between 0 and 4"):
        count_mismatches(guides, sites)


def test_non_integer_encoding():
    guides = np.array([[0.0, 1.0, 2.0, 3.0]])
    sites = np.array([[0, 1, 2, 3]])

    with pytest.raises(ValueError, match="must contain integers"):
        count_mismatches(guides, sites)



def test_count_mismatches_matrix():
    guides = np.array([
        [0, 1, 2, 3],
        [0, 0, 0, 0]
    ])

    sites = np.array([
        [0, 1, 2, 3],
        [1, 1, 0, 2],
        [0, 0, 0, 0]
    ])

    result = count_mismatches_matrix(guides, sites)

    expected = np.array([
        [0, 3, 3],
        [3, 3, 0]
    ])

    np.testing.assert_array_equal(result, expected)


def test_count_mismatches_matrix_empty_guides():
    guides = np.empty((0, 4), dtype=np.uint8)
    sites = np.array([[0, 1, 2, 3]])

    result = count_mismatches_matrix(guides, sites)

    assert result.shape == (0, 1)


def test_count_mismatches_matrix_empty_sites():
    guides = np.array([[0, 1, 2, 3]])
    sites = np.empty((0, 4), dtype=np.uint8)

    result = count_mismatches_matrix(guides, sites)

    assert result.shape == (1, 0)


def test_count_mismatches_matrix_different_lengths():
    guides = np.array([[0, 1, 2, 3]])
    sites = np.array([[0, 1, 2]])

    with pytest.raises(ValueError, match="same sequence length"):
        count_mismatches_matrix(guides, sites)
def test_shared_memory_matches_original_matrix():
    guides = np.array(
        [
            [0, 1, 2, 3] * 5,
            [3, 2, 1, 0] * 5,
        ],
        dtype=np.uint8,
    )

    sites = np.array(
        [
            [0, 1, 2, 3] * 5,
            [3, 2, 1, 0] * 5,
            [0, 0, 0, 0] * 5,
        ],
        dtype=np.uint8,
    )

    expected = count_mismatches_matrix(guides, sites)
    actual = count_mismatches_matrix_shared(guides, sites)

    np.testing.assert_array_equal(actual, expected)


def test_shared_memory_empty_guides():
    guides = np.empty((0, 20), dtype=np.uint8)
    sites = np.zeros((2, 20), dtype=np.uint8)

    result = count_mismatches_matrix_shared(guides, sites)

    assert result.shape == (0, 2)


def test_shared_memory_empty_sites():
    guides = np.zeros((2, 20), dtype=np.uint8)
    sites = np.empty((0, 20), dtype=np.uint8)

    result = count_mismatches_matrix_shared(guides, sites)

    assert result.shape == (2, 0)


def test_shared_memory_rejects_non_20_base_sequences():
    guides = np.zeros((2, 10), dtype=np.uint8)
    sites = np.zeros((3, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="20-base"):
        count_mismatches_matrix_shared(guides, sites)
def test_shared_memory_multiple_cuda_blocks():
    guides = np.zeros((1, 20), dtype=np.uint8)
    sites = np.zeros((129, 20), dtype=np.uint8)

    # Add one mismatch in the final candidate (second CUDA block).
    sites[128, 5] = 1

    result = count_mismatches_matrix_shared(guides, sites)

    assert result.shape == (1, 129)
    assert np.all(result[0, :128] == 0)
    assert result[0, 128] == 1


