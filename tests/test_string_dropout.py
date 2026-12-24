"""String dropout: training-only, seeded, and the same masking as the masked test set."""
import json
from pathlib import Path
from types import SimpleNamespace

from namerec.clean import MASK, mask_record
from namerec.train import load_splits, string_dropout

ROOT = Path(__file__).resolve().parents[1]


def rec(i: int) -> dict:
    return {"id": f"p/t/gcc-O0/{i:x}", "tokens": ["buf", "grow"], "strings": ["buf_grow: out of memory", "ok"],
            "pseudocode": f'void FUN_{i:08x}(void)\n{{\n  puts("buf_grow: out of memory");\n  puts("ok");\n}}\n'}


RECS = [rec(i) for i in range(400)]


def test_masked_records_equal_test_set_masking():
    out, n = string_dropout(RECS, 0.5, 1234)
    masked = [o for o, r in zip(out, RECS) if o is not r]
    assert n == len(masked) > 0
    for o in masked:
        original = next(r for r in RECS if r["id"] == o["id"])
        assert o == mask_record(original)
        assert o["strings"] == [MASK, "ok"] and '"buf_grow' not in o["pseudocode"]


def test_seeded_rate_and_order_independent():
    a, n_a = string_dropout(RECS, 0.5, 1234)
    b, n_b = string_dropout(RECS, 0.5, 1234)
    assert a == b and n_a == n_b
    assert 150 < n_a < 250                                  # ~ p * 400
    c, _ = string_dropout(RECS, 0.5, 99)
    assert [x is r for x, r in zip(c, RECS)] != [x is r for x, r in zip(a, RECS)]  # another seed, another draw
    rev, _ = string_dropout(RECS[::-1], 0.5, 1234)          # the draw follows the record, not its position
    assert {r["id"] for r in rev if r["strings"][0] == MASK} == {r["id"] for r in a if r["strings"][0] == MASK}
    assert string_dropout(RECS, 0.0, 1234) == (RECS, 0)


def test_only_train_is_masked(tmp_path):
    for split in ("train", "val", "test", "test_masked"):
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in RECS))
    tcfg = {"seed": 1234, "string_dropout_p": 1.0, "max_train_samples": None}
    train, val, n = load_splits(SimpleNamespace(dataset=tmp_path), tcfg)
    assert n == len(train) == len(RECS) and all(r["strings"][0] == MASK for r in train)
    assert val == RECS                                       # val untouched even at p = 1


def test_eval_code_never_applies_string_dropout():
    """Only the trainer knows the option: evaluation and the server read the dataset files unchanged."""
    users = [p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py")
             if "string_dropout" in p.read_text()]
    users += [p.relative_to(ROOT).as_posix() for d in ("scripts", "server") for p in (ROOT / d).rglob("*.py")
              if "string_dropout" in p.read_text()]
    # scripts/sae_copy.py builds its SAE fitting set from *train* functions with the same draw; it never
    # touches val or test records with it
    assert "src/namerec/train.py" in users
    assert set(users) <= {"src/namerec/train.py", "scripts/sae_copy.py"}
