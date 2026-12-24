"""The documentation: links and headings exist, the API page is current, the examples run."""
import ast
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted(p for p in ROOT.rglob("*.md") if not {"build", ".git", ".pytest_cache"} & set(p.relative_to(ROOT).parts))


def blocks(path):
    return re.findall(r"^```python\n(.*?)^```", path.read_text(encoding="utf-8"), re.S | re.M)


def headings(path):
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.S | re.M)
    found, seen = set(), {}
    for h in re.findall(r"^#+ (.*)$", text, re.M):
        slug = re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-")
        seen[slug] = seen.get(slug, -1) + 1
        found.add("%s-%d" % (slug, seen[slug]) if seen[slug] else slug)          # as GitHub numbers repeated headings
    return found


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links(page):
    text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.S | re.M)
    for target, anchor in re.findall(r"\]\(([^)#\s]*)(?:#([^)\s]*))?\)", text):
        if target.startswith(("http:", "https:")):
            continue
        path = (page.parent / target).resolve() if target else page
        assert path.exists(), target
        assert not anchor or anchor in headings(path), target + "#" + anchor


def test_every_page_is_in_the_index():
    index = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    assert [p.name for p in (ROOT / "docs").glob("*.md") if p.name != "README.md" and "(%s)" % p.name not in index] == []


def footers():
    """The last line of every page, from the order of the pages in docs/README.md."""
    index = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    pages = re.findall(r"^\| \[([^\]]+)\]\(([\w-]+\.md)\) \|", index, re.M)
    for i, (_, name) in enumerate(pages):
        links = ["Previous: [%s](%s)" % pages[i - 1]] * (i > 0) + ["[All pages](README.md)"]
        links += ["Next: [%s](%s)" % x for x in pages[i + 1:i + 2]]
        yield name, " · ".join(links)


def test_pages_lead_to_the_next_page():
    for name, footer in footers():
        assert (ROOT / "docs" / name).read_text(encoding="utf-8").endswith("\n\n---\n\n%s\n" % footer), "docs/%s must end with: %s" % (name, footer)


def test_quoted_messages_are_in_the_source():
    """docs/troubleshooting.md quotes messages. The sign … stands for a value."""
    files = [ROOT / "build_lib.py", *(ROOT / "mlcodec_replay").rglob("*.py")]
    source = "\n".join(n.value for f in files for n in ast.walk(ast.parse(f.read_text(encoding="utf-8")))
                       if isinstance(n, ast.Constant) and isinstance(n.value, str))
    page = (ROOT / "docs" / "troubleshooting.md").read_text(encoding="utf-8")
    quotes = re.findall(r"^(?:###.*?|\| )`([^`]+)`", page, re.M)
    assert len(quotes) > 30
    assert [q for q in quotes for part in q.split("…") if part.strip(" .:") and part.strip() not in source] == []


def test_api_page_is_current():
    assert subprocess.run([sys.executable, str(ROOT / "tools" / "api_docs.py"), "--check"]).returncode == 0, "run tools/api_docs.py"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_examples_are_python(page):
    if page.name != "api.md":                        # signatures, not programs
        for code in blocks(page):
            ast.parse(code)


# Blocks that run one after another in a new directory.
RUN = {"README.md": [0], "docs/getting-started.md": [0, 1, 2], "docs/recording.md": [0], "docs/restoring.md": [0, 1], "docs/search.md": [1],
       "docs/resuming.md": [0], "docs/guard.md": [0, 1], "docs/step-files.md": [0, 1]}


@pytest.mark.parametrize("name", RUN)
def test_examples_run(name, tmp_path):
    pytest.importorskip("torch")
    code = "\n".join(blocks(ROOT / name)[i] for i in RUN[name])
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1")
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize("name, end", [("minimal", "after step 10: True"), ("broken_run", "{'main': 150, 'old-rate': 150}"),
                                       ("resume_after_crash", "the same bits: True")])
def test_example_programs(name, end, tmp_path):
    pytest.importorskip("torch")
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1")
    done = subprocess.run([sys.executable, str(ROOT / "examples" / (name + ".py"))], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().endswith(end), done.stdout
    assert end in (ROOT / "examples" / "README.md").read_text(encoding="utf-8")


def test_version_is_the_same_everywhere():
    import mlcodec_replay
    version = mlcodec_replay.__version__
    for name, pattern in (("pyproject.toml", r'(?m)^version = "(.+)"$'), ("CITATION.cff", r'(?m)^version: "?([^"\n]+)"?$'),
                          ("CHANGELOG.md", r"(?m)^## \[(.+?)\]")):
        assert re.search(pattern, (ROOT / name).read_text(encoding="utf-8")).group(1) == version, name
