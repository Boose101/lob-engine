"""Smoke tests for the Python package."""

import importlib

import pytest

import lob_engine


def test_package_exposes_version():
    assert isinstance(lob_engine.__version__, str)
    assert lob_engine.__version__


@pytest.mark.parametrize("name", ["alpha", "eval"])
def test_subpackages_import(name):
    importlib.import_module(f"lob_engine.{name}")


def test_extension_version():
    core = pytest.importorskip(
        "lob_engine._core", reason="compiled extension not built"
    )
    assert core.version() == core.__version__ == lob_engine.__version__
