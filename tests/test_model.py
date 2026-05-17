import pytest
import torch
from data import load_config, get_dataloaders
from model import MNISTClassifier

CONFIG_PATH = "config.yaml"


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def model(config: dict) -> MNISTClassifier:
    return MNISTClassifier(config)


def test_output_shape(model: MNISTClassifier, config: dict) -> None:
    x = torch.randn(8, 1, 28, 28)
    out = model(x)
    assert out.shape == (8, config["model"]["output"])


def test_output_has_ten_classes(model: MNISTClassifier) -> None:
    out = model(torch.randn(4, 1, 28, 28))
    assert out.shape[1] == 10


def test_no_nan_in_output(model: MNISTClassifier) -> None:
    out = model(torch.randn(4, 1, 28, 28))
    assert not torch.isnan(out).any()


def test_flat_input_also_works(model: MNISTClassifier) -> None:
    x = torch.randn(3, 1, 28, 28)
    out = model(x)
    assert out.shape == (3, 10)


def test_dataloader_split_sizes(config: dict) -> None:
    train_loader, val_loader, test_loader = get_dataloaders(config)
    assert len(train_loader.dataset) == config["data"]["train_size"]
    assert len(val_loader.dataset) == config["data"]["val_size"]
    assert len(test_loader.dataset) == 10000


def test_train_val_no_overlap(config: dict) -> None:
    train_loader, val_loader, _ = get_dataloaders(config)
    train_indices = set(train_loader.dataset.indices)
    val_indices = set(val_loader.dataset.indices)
    assert train_indices.isdisjoint(val_indices)


def test_dataloader_batch_shape(config: dict) -> None:
    train_loader, _, _ = get_dataloaders(config)
    images, labels = next(iter(train_loader))
    assert images.shape == (config["data"]["batch_size"], 1, 28, 28)
    assert labels.shape == (config["data"]["batch_size"],)
