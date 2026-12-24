import pytest

from namerec.decompile import decompile_binary


def test_refuses_unstripped_binary(tmp_path):
    with pytest.raises(ValueError):
        decompile_binary(tmp_path / "prog", tmp_path / "out.json", tmp_path, {"decompile": {}})
