from namerec import clean

CODE_A = """
undefined8 FUN_00101189(long param_1,int param_2)

{
  int local_c;

  local_c = FUN_00101139(param_1);
  if (DAT_00104010 != 0) goto LAB_001011b0;
  puts("hello parse error");
LAB_001011b0:
  return *(undefined8 *)(param_1 + 0x10);
}
"""
CODE_B = CODE_A.replace("00101189", "00402a10").replace("00101139", "00402000") \
    .replace("00104010", "00409990").replace("001011b0", "00402a44") \
    .replace("local_c", "local_1c").replace("param_2", "param_4")


def test_dedupe_normalization_removes_addresses_and_locals():
    n = clean.normalize_for_dedupe(CODE_A)
    assert "00101189" not in n and "local_c" not in n and "param_1" not in n
    assert "FUN" in n and "DAT" in n and "LAB" in n
    assert "0x10" in n  # small constants are kept


def test_dedupe_hash_equal_for_relocated_copy():
    assert clean.dedupe_hash(CODE_A) == clean.dedupe_hash(CODE_B)


def test_dedupe_hash_differs_for_different_logic():
    assert clean.dedupe_hash(CODE_A) != clean.dedupe_hash(CODE_A.replace("+ 0x10", "+ 0x18"))


def test_large_hex_constants_are_addresses():
    assert clean.normalize_for_dedupe("x = 0x104010;") == "x = ADDR;"


def test_body_line_count():
    assert clean.body_line_count(CODE_A) == 6
    assert clean.body_line_count("void FUN_1(void)\n\n{\n  return;\n}\n") == 1
    assert clean.body_line_count("") == 0


def test_stub_filter():
    assert clean.is_stub_function({"name": "FUN_1", "is_thunk": True}, None)
    assert clean.is_stub_function({"name": "FUN_1", "section": ".plt.sec"}, None)
    assert clean.is_stub_function({"name": "FUN_1", "section": ".text"}, "frame_dummy")
    assert clean.is_stub_function({"name": "entry", "section": ".text"}, "_start")
    assert clean.is_stub_function({"name": "_DT_INIT", "section": ".init"}, None)
    assert clean.is_stub_function({"name": "FUN_1", "section": ".text"}, "parse.cold")
    assert not clean.is_stub_function({"name": "FUN_1", "section": ".text"}, "parse_value")
    assert not clean.is_stub_function({"name": "FUN_1", "section": ".text"}, None)


def test_leak_detection_and_mask():
    rec = {"tokens": ["parse", "value"], "strings": ["hello parse error", "other"],
           "pseudocode": CODE_A}
    assert clean.leaked_tokens(rec["strings"], rec["pseudocode"], rec["tokens"]) == ["parse"]
    m = clean.mask_record(rec)
    assert m["strings"] == [clean.MASK, "other"]
    assert "parse error" not in m["pseudocode"] and clean.MASK in m["pseudocode"]
    assert clean.leaked_tokens(m["strings"], m["pseudocode"], rec["tokens"]) == []
    assert rec["strings"][0] == "hello parse error"  # original untouched


def test_short_tokens_do_not_count_as_leak():
    assert clean.leaked_tokens(["a to b"], "", ["to", "b"]) == []


def test_called_identifiers_ignore_strings_and_comments():
    ids = clean.called_identifiers('/* secret_fn() */ x = FUN_001(a); puts("my_func(1)"); free(p);')
    assert {"FUN_001", "puts", "free"} <= ids
    assert "secret_fn" not in ids and "my_func" not in ids
