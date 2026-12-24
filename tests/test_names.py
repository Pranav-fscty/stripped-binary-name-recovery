import pytest

from namerec.names import (is_stub_name, normalize_name, parse_model_output, split_name,
                           strip_compiler_suffix)


@pytest.mark.parametrize("name,expected", [
    ("parse_http_request", ["parse", "http", "request"]),
    ("parseHTTPRequest", ["parse", "http", "request"]),
    ("cJSON_ParseWithOpts", ["c", "json", "parse", "with", "opts"]),
    ("sha256_init", ["sha256", "init"]),
    ("MD5Init", ["md5", "init"]),
    ("__internal_alloc", ["internal", "alloc"]),
    ("editorRowInsertChar", ["editor", "row", "insert", "char"]),
    ("utf8proc_tolower", ["utf8", "proc", "tolower"]),
    ("main", ["main"]),
    ("X", ["x"]),
    ("lookup.isra.0", ["lookup"]),
    ("json_value_free.part.0", ["json", "value", "free"]),
    ("___", []),
])
def test_split_name(name, expected):
    assert split_name(name) == expected


def test_normalize_name_is_lowercase_snake():
    assert normalize_name("cJSON_GetObjectItem") == "c_json_get_object_item"
    assert normalize_name("already_snake") == "already_snake"


def test_normalize_idempotent():
    for n in ["parseHTTPRequest", "sha256_init", "cJSON_New_Item"]:
        assert normalize_name(normalize_name(n)) == normalize_name(n)


def test_strip_compiler_suffix():
    assert strip_compiler_suffix("foo.constprop.1") == ("foo", False)
    assert strip_compiler_suffix("foo.cold") == ("foo", True)
    assert strip_compiler_suffix("foo.part.0.cold") == ("foo", True)
    assert strip_compiler_suffix("foo") == ("foo", False)


@pytest.mark.parametrize("name", ["_start", "frame_dummy", "__libc_csu_init", "__libc_csu_fini",
                                  "register_tm_clones", "deregister_tm_clones", "_init", "_fini",
                                  "__do_global_dtors_aux", "__x86.get_pc_thunk.bx", "foo.cold"])
def test_stub_names_detected(name):
    assert is_stub_name(name)


@pytest.mark.parametrize("name", ["main", "parse_value", "init", "start_server", "foo.isra.0", None, ""])
def test_real_names_not_stubs(name):
    assert not is_stub_name(name)


def test_parse_model_output():
    assert parse_model_output("parse_value\nextra") == ["parse", "value"]
    assert parse_model_output("`getItem`") == ["get", "item"]
    assert parse_model_output("read_file(path)") == ["read", "file"]
    assert parse_model_output("   ") == []
