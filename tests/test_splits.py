"""Tests for dataset splitting."""

from lumoxic_data.generator import PhotonDataGenerator
from lumoxic_data.splits import Splitter


def test_train_test():
    gen = PhotonDataGenerator()
    samples = gen.generate(100)
    train, test = Splitter.train_test(samples, test_ratio=0.2)
    assert len(train) == 80
    assert len(test) == 20


def test_train_val_test():
    gen = PhotonDataGenerator()
    samples = gen.generate(100)
    train, val, test = Splitter.train_val_test(samples, val_ratio=0.1, test_ratio=0.1)
    assert len(val) == 10
    assert len(test) == 10
    assert len(train) == 80


def test_kfold():
    gen = PhotonDataGenerator()
    samples = gen.generate(50)
    folds = Splitter.kfold(samples, k=5)
    assert len(folds) == 5
    for train, test in folds:
        assert len(train) + len(test) == 50


def test_stratified():
    gen = PhotonDataGenerator()
    samples = gen.generate(100)
    train, test = Splitter.stratified(samples, test_ratio=0.2)
    assert len(train) + len(test) == 100
