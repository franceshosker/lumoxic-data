"""Tests for preprocessor."""

from lumoxic_data.generator import PhotonDataGenerator
from lumoxic_data.preprocessor import Preprocessor


def test_normalize_angles():
    gen = PhotonDataGenerator()
    samples = gen.generate(10, bounces=4)
    normed = Preprocessor.normalize_angles(samples)
    for s in normed:
        assert 0 <= s.angle <= 1
        for b in s.bounces:
            assert 0 <= b <= 1


def test_pad_bits():
    gen = PhotonDataGenerator()
    samples = gen.generate(10, bounces=4)
    padded = Preprocessor.pad_bits(samples, 16)
    for s in padded:
        assert len(s.bits) == 16


def test_filter_by_wavelength():
    gen = PhotonDataGenerator()
    samples = gen.generate(100)
    filtered = Preprocessor.filter_by_wavelength(samples, 400, 500)
    for s in filtered:
        assert 400 <= s.wavelength <= 500


def test_augment_flip():
    gen = PhotonDataGenerator()
    samples = gen.generate(10, bounces=4)
    augmented = Preprocessor.augment_flip(samples)
    assert len(augmented) == 20
