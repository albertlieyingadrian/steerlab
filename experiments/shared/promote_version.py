"""Make a note's Version C its main page and archive Version A (see STYLE.md,
"Archiving an earlier version").

    python experiments/shared/promote_version.py [--keep-b] <note> [<note> ...]

- report/index.html (Version A) -> archive/version-a/index.html, links one folder
  deeper, assets from ../../report/, canonical to report/, noindex, Archived banner.
- report-v3/index.html (Version C) -> report/index.html, "../report/" asset paths
  made local, canonical to report/, "(Version C)" dropped from the title, links into
  Version A removed (it is lab-only now). With --keep-b, its version banner points
  at Version B (report-v2/) instead of being dropped.
- report-v3/index.html becomes a redirect to ../report/ that keeps the #hash.
- --keep-b also repoints Version B's banner from Version A to Version C.

Stops if a link into Version A survives in Version C, so each note gets a hand check.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

SITE = "https://albertlieyingadrian.github.io/steerlab/experiments"
ROOT = Path(__file__).resolve().parents[1]
SKIP = ("http:", "https:", "mailto:", "data:", "#", "javascript:", "/")
BANNER_RE = re.compile(r'<p class="version-banner"[^>]*>.*?</p>', re.S)
A_REF_RE = re.compile(r'.{0,120}(?:href="\.\./report/(?:#[^"]*)?"|Version A\b).{0,80}')


def deeper(url: str) -> str:
    """A relative URL written from report/, rewritten for archive/version-a/."""
    if url.startswith(SKIP):
        return url
    if url.startswith("../report-v3/"):
        return "../../report/" + url[len("../report-v3/") :]
    if url.startswith("../"):
        return "../" + url
    return "../../report/" + url


def archive_a(note: str, date_label: str) -> None:
    html = (ROOT / note / "report" / "index.html").read_text()
    html = re.sub(r'((?:href|src)=")([^"]*)(")', lambda m: m[1] + deeper(m[2]) + m[3], html)
    html = re.sub(
        r'<link rel="canonical"[^>]*>',
        f'<link rel="canonical" href="{SITE}/{note}/report/">\n<meta name="robots" content="noindex">',
        html,
        count=1,
    )
    banner = (
        f'<p class="version-banner" id="version"><strong>Archived.</strong> This is Version A, '
        f"the full study, kept as it stood on {date_label}. The current write-up is Version C "
        f'→ <a href="../../report/">Version C</a></p>'
    )
    if BANNER_RE.search(html):
        html = BANNER_RE.sub(lambda m: banner, html, count=1)
    else:
        html, n = re.subn(r"(<article[^>]*>\s*\n)", lambda m: m[1] + "  " + banner + "\n", html, count=1)
        if not n:
            sys.exit(f"{note}: could not place the Archived banner in Version A")
    if ".version-banner" not in html.split("</style>")[0]:
        html = html.replace(
            "</style>",
            "  .version-banner { font-family: var(--font-mono); font-size: .78rem; "
            "line-height: 1.55; color: var(--ink-soft); border: 1px solid var(--rule); "
            "border-radius: 4px; padding: .5rem .75rem; margin: 0 0 1.2rem; }\n"
            "  .version-banner a { color: var(--ink); }\n</style>",
            1,
        )
    dst = ROOT / note / "archive" / "version-a" / "index.html"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(html)


def full_numbers(note: str) -> str:
    base = ROOT / note
    links = []
    for rel, label in (("results/README.md", "results/"), ("results/summary.json", "results/summary.json")):
        if (base / rel).exists():
            links.append(f'<a href="../{rel}">{label}</a>')
            break
    if (base / "PREREGISTRATION.md").exists():
        links.append('the <a href="../PREREGISTRATION.md">pre-registration</a>')
    if (base / "README.md").exists():
        links.append('the <a href="../README.md">code README</a>')
    if not links:
        sys.exit(f"{note}: nothing to point the 'Full numbers' line at")
    head = ", ".join(links[:-1])
    return "<p><strong>Full numbers:</strong> " + (head + " and " if head else "") + links[-1] + ".</p>"


def promote_c(note: str, keep_b: bool) -> None:
    src = ROOT / note / "report-v3" / "index.html"
    html = src.read_text()
    if keep_b:
        banner = (
            '<p class="version-banner" id="version">Two write-ups of the same study. This is Version C, '
            'proposal-style. Version B is the reader-first write-up → <a href="../report-v2/">Version B</a></p>'
        )
        html, n = BANNER_RE.subn(lambda m: banner, html, count=1)
        if not n:
            sys.exit(f"{note}: Version C has no version banner to repoint at Version B")
    else:
        html = re.sub(r'\s*<p class="version-banner"[^>]*>.*?</p>', "", html, count=1, flags=re.S)
    html = re.sub(r"<p><strong>In Version A[^<]*</strong>.*?</p>", lambda m: full_numbers(note), html, flags=re.S)
    html = html.replace(' · full study in <a href="../report/">Version A</a>', "")
    html = re.sub(r'; <a href="\.\./report/#[^"]*">Version A[^<]*</a>', "", html)
    html = html.replace(', <a href="../report/">Version A</a>,', ",")
    left = [m.group(0) for m in A_REF_RE.finditer(html)]
    if left:
        sys.exit(f"{note}: links or mentions of Version A remain in Version C:\n  " + "\n  ".join(left))
    html = html.replace('"../report/', '"')
    html = html.replace(f"{SITE}/{note}/report-v3/", f"{SITE}/{note}/report/")
    html = re.sub(r"\s*\(Version C\)", "", html)
    html = re.sub(r'(content=")Proposal-style write-up: (\w)', lambda m: m[1] + m[2].upper(), html)
    if "report-v3" in html:
        sys.exit(f"{note}: 'report-v3' still appears in Version C")
    title = re.search(r"<title>(.*?)</title>", html, flags=re.S)[1].strip()
    (ROOT / note / "report" / "index.html").write_text(html)
    src.write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved: {title}</title>
<link rel="canonical" href="{SITE}/{note}/report/">
<meta name="robots" content="noindex">
<meta http-equiv="refresh" content="0; url=../report/">
<script>location.replace("../report/" + location.hash);</script>
</head>
<body>
<p>Version C now lives at <a href="../report/">{note}/report/</a>.</p>
</body>
</html>
""")


def repoint_b(note: str) -> None:
    path = ROOT / note / "report-v2" / "index.html"
    html = path.read_text()
    banner = (
        '<p class="version-banner" id="version">Two write-ups of the same study. This is Version B, '
        'reader-first. Version C is the proposal-style write-up → <a href="../report/">Version C</a></p>'
    )
    html, n = BANNER_RE.subn(lambda m: banner, html, count=1)
    if not n:
        print(f"{note}: Version B has no version banner; add one by hand")
    path.write_text(html)
    # After the move, ../report/ is Version C, so only a mention of Version A is a leftover.
    rest = [m.group(0) for m in re.finditer(r".{0,120}Version A\b.{0,80}", html)]
    if rest:
        print(f"{note}: Version B still mentions or links Version A; fix by hand:\n  " + "\n  ".join(rest))


def main() -> None:
    keep_b = "--keep-b" in sys.argv
    for note in [a for a in sys.argv[1:] if not a.startswith("--")]:
        archive_a(note, "Dec 14, 2026")
        promote_c(note, keep_b)
        if keep_b:
            repoint_b(note)
        print(f"{note}: Version C is now report/; Version A archived")


if __name__ == "__main__":
    main()
