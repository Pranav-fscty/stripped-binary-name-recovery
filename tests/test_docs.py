"""Docs: relative links resolve, and the generated README table matches results/."""
import re

import pytest

from namerec.config import ROOT
from namerec.report import BEGIN, END, render_readme, update_file

DOCS = ["README.md", "FINAL_REPORT.md", "TESTING.md", "docs/RESULTS.md", "docs/INTERPRETABILITY.md", "docs/KAGGLE.md",
        "release/hf/README.md", "release/hf/FILES.md"]


def _prose(path):
    return re.sub(r"^```.*?^```", "", path.read_text(), flags=re.M | re.S)


def _anchors(path):
    """GitHub's heading ids (duplicates get -1, -2, ...)."""
    seen, out = {}, set()
    for h in re.findall(r"^#+ (.*)$", _prose(path), re.M):
        a = re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")
        out.add(f"{a}-{seen[a]}" if a in seen else a)
        seen[a] = seen.get(a, 0) + 1
    return out


@pytest.mark.parametrize("doc", DOCS)
def test_relative_links_resolve(doc):
    src = ROOT / doc
    for link in re.findall(r"\]\(([^)\s]+)\)", _prose(src)):
        if re.match(r"[a-z]+:", link):
            continue
        file, _, frag = link.partition("#")
        target = (src.parent / file) if file else src
        assert target.exists(), f"{doc}: {link}"
        assert not frag or frag in _anchors(target), f"{doc}: {link}"


def test_readme_table_is_current():
    block = (ROOT / "README.md").read_text().split(BEGIN)[1].split(END)[0]
    assert block.strip() == render_readme().strip()


def test_update_file_replaces_only_the_marked_block(tmp_path):
    f = tmp_path / "x.md"
    f.write_text(f"before\n{BEGIN}\nold\n{END}\nafter\n")
    update_file(f, "new")
    once = f.read_text()
    update_file(f, "new")
    assert f.read_text() == once == f"before\n{BEGIN}\n\nnew\n{END}\nafter\n"
