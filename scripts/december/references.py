"""Check outbound references at a fixed public revision without consulting prior reviews.

Run from the root with `uv run --frozen python scripts/december/references.py`.
External status and latest-version metadata are observations and can change on replay.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx

REVISION = "9400965cce4dbb2e251f43b2faff1026c7b9878c"
SOURCES = ("README.md", "reports/paper/paper.md", "reports/literature-review.md",
           "reports/state-of-the-art-review.md", "reports/standardized-methods-review.md")
REPOSITORY = "https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/"
# These sources use Markdown destinations or TeX href arguments. Retain the
# parenthesized year in the Terpstra DOI and exclude both kinds of delimiter.
URL = re.compile(r'https?://(?:[^\s()<>"\x60\[\]{}]|\([^()\s]+\))+')
ARXIV = re.compile(r"https://arxiv\.org/(abs|html|pdf)/(\d{4}\.\d{4,5})$")
OUTPUT = Path("results/december/references.json")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], encoding="utf-8")


def collect() -> tuple[dict, dict]:
    """Read the exact frozen texts, preserving repeated occurrences and source lines."""
    files = set(git("ls-tree", "-r", "--name-only", REVISION, "--", *SOURCES).splitlines())
    counts = {}
    locations = defaultdict(lambda: defaultdict(list))
    for path in SOURCES:
        if path not in files:
            counts[path] = {"status": "absent_at_revision"}
            continue
        source = git("show", f"{REVISION}:{path}")
        for m in URL.finditer(source):
            locations[m.group()][path].append(source.count("\n", 0, m.start()) + 1)
        n = len(re.findall(r"https?://", source))
        if n != sum(len(rows.get(path, [])) for rows in locations.values()):
            raise ValueError(f"Unparsed external reference in {path}")
        counts[path] = {"status": "checked", "occurrences": n}
    return counts, locations


def arxiv_metadata(client: httpx.Client, ids: list[str]) -> tuple[str, dict]:
    """One Atom query for all IDs. https://info.arxiv.org/help/api/user-manual.html"""
    query = "https://export.arxiv.org/api/query?id_list=" + ",".join(ids) + f"&max_results={len(ids)}"
    response = client.get(query)
    response.raise_for_status()
    records = {}
    for entry in ElementTree.fromstring(response.content).findall("{*}entry"):
        version = entry.findtext("{*}id").split("/")[-1]
        key = version.split("v")[0]
        if key in records or key not in ids:
            raise ValueError(f"Unexpected arXiv identifier {version}")
        records[key] = {
            "version": version,
            "title": " ".join(entry.findtext("{*}title").split()),
            "authors": [a.text.strip() for a in entry.findall("{*}author/{*}name")],
            "submitted": entry.findtext("{*}published"),
            "updated": entry.findtext("{*}updated"),
        }
    return query, records


def project_url(url: str) -> dict:
    """Check linked Git objects without treating historical audit content as evidence."""
    kind, ref, path = url.removeprefix(REPOSITORY).split("/", 2)
    ref = REVISION if ref == "main" else ref
    obj = subprocess.run(["git", "cat-file", "-t", f"{ref}:{path}"], capture_output=True, text=True)
    actual = obj.stdout.strip()
    status = "git_object" if kind == actual else "git_kind_mismatch" if actual else "git_unresolved"
    return {"status": status, "git_ref": ref, "git_kind": actual or None}


def check_bibliography(records: dict) -> list[dict]:
    """Compare explicit manuscript author surnames and titles to arXiv metadata.

    The source is frozen. These simple parsing rules cover its single-line arXiv
    bibliography bullets. Publication years and venues need separate assessment.
    """
    def normalized(text: str) -> str:
        return re.sub(r"\W", "", text).casefold()

    rows = []
    paper = git("show", f"{REVISION}:reports/paper/paper.md")
    for line_number, line in enumerate(paper.splitlines(), 1):
        if not (line.startswith("- ") and "arxiv.org/abs/" in line):
            continue
        cited, target = re.search(r"\[arXiv:([\d.]+)\]\(https://arxiv.org/abs/([\d.]+)\)", line).groups()
        names, title_and_venue = re.split(r" \d{4}\. ", line[2:], maxsplit=1)
        surnames = re.split(r", | and ", names.removesuffix(" et al."))
        record = records.get(target)
        rows.append({
            "line": line_number, "arxiv_id": target, "label_matches": cited == target,
            "title_matches": normalized(record["title"]) in normalized(title_and_venue) if record else None,
            "named_surnames_match": (
                [a.split()[-1] for a in record["authors"][:len(surnames)]] == surnames if record else None
            ),
        })
    return rows


def crossref(client: httpx.Client, doi: str) -> dict:
    """Verify DOI identity even when a publisher blocks automated content access.

    https://www.crossref.org/documentation/retrieve-metadata/rest-api/
    """
    api = "https://api.crossref.org/works/" + doi
    try:
        response = client.get(api)
        response.raise_for_status()
        item = response.json()["message"]
        if item["DOI"].casefold() != doi.casefold():
            return {"api": api, "status": "doi_mismatch"}
        title = re.sub("<[^>]+>", "", item["title"][0])
        return {
            "api": api, "status": "doi_metadata", "title": " ".join(title.split()),
            "authors": [a["family"] for a in item["author"]],
            "year": item["published"]["date-parts"][0][0],
            "journal": item["container-title"][0], "volume": item["volume"], "pages": item["page"],
        }
    except (httpx.HTTPError, KeyError, ValueError, IndexError) as error:
        return {"api": api, "status": "doi_unresolved", "error": type(error).__name__}


def probe(client: httpx.Client, url: str) -> dict:
    """Limit HTML title inspection to the opening bytes. Never execute remote content."""
    try:
        with client.stream("GET", url) as r:
            info = {"http": r.status_code, "resolved": str(r.url), "status": "http_unconfirmed"}
            if not r.is_success:
                return info
            chunk = next(r.iter_bytes(chunk_size=65536), b"")
            info["status"] = "http_success" if chunk else "empty"
            if r.url.path.endswith(".pdf") or "/pdf/" in r.url.path:
                if not chunk.startswith(b"%PDF"):
                    info["status"] = "unexpected_format"
            else:
                found = re.search(r"<title\b[^>]*>(.*?)</title>", chunk.decode("utf-8", "replace"), re.I | re.S)
                if found:
                    title = " ".join(unescape(found[1]).split())
                    info["page_title"] = title[:350]
                    if re.search(r"not found|access denied|just a moment|captcha|attention required|404 error|client challenge|^redirecting$", title, re.I):
                        info["status"] = "title_warning"
            return info
    except httpx.HTTPError as error:
        return {"status": "request_error", "error": type(error).__name__}


def main() -> None:
    sources, locations = collect()
    ids = sorted({m[2] for url in locations if (m := ARXIV.fullmatch(url))})
    links = {}
    hosts = defaultdict(list)
    checked = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with httpx.Client(follow_redirects=True, timeout=20, headers={"User-Agent": "VMI-ReferenceCheck/1.0"}) as client:
        query, records = arxiv_metadata(client, ids)
        doi_records = {u: crossref(client, u.removeprefix("https://doi.org/"))
                       for u in sorted(locations) if u.startswith("https://doi.org/")}
        for url in sorted(locations):
            arxiv = ARXIV.fullmatch(url)
            if arxiv and arxiv[1] == "abs":
                links[url] = {"status": "arxiv_metadata" if arxiv[2] in records else "arxiv_unresolved"}
            elif url.startswith(REPOSITORY):
                links[url] = project_url(url)
            else:
                hosts[urlsplit(url).hostname].append(url)

        def check_host(urls: list[str]) -> None:
            # One request at a time per origin. Respect https://arxiv.org/robots.txt.
            for i, url in enumerate(urls):
                if i:
                    time.sleep(15 if url.startswith("https://arxiv.org/") else 1)
                links[url] = probe(client, url)
                if links[url].get("http") == 403 and url.startswith("https://arxiv.org/"):
                    for later in urls[i + 1:]:
                        links[later] = {"status": "host_denied"}
                    break

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(check_host, sorted(hosts.values(), key=len, reverse=True)))

    for url, row in links.items():
        row["lines"] = locations[url]
        if arxiv := ARXIV.fullmatch(url):
            row["arxiv_id"] = arxiv[2]
    summary = Counter(row["status"] for row in links.values())
    result = {
        "revision": REVISION, "started_utc": checked, "files": sources,
        "scope": [
            "All literal outbound HTTP(S) references in the listed frozen texts.",
            "arxiv_metadata verifies the identifier via the official API, without a separate GET per abstract.",
            "Crossref DOI metadata and direct link responses are checked separately.",
            "Project GitHub links use local object type checks, resolving main against the frozen revision.",
            "Other links use an HTTP GET with redirects and partial content inspection. Access failures can be transient.",
            "A resolved URL or matching bibliographic record does not verify claims or replicate experiments.",
        ],
        "distinct_urls": len(links), "status_counts": summary,
        "arxiv_query": query, "arxiv_records": records, "crossref": doi_records, "links": links,
        "manuscript_arxiv_bibliography": check_bibliography(records),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"{OUTPUT}  {len(links)} distinct URLs, {len(records)}/{len(ids)} arXiv records, {dict(summary)}")


if __name__ == "__main__":
    main()
