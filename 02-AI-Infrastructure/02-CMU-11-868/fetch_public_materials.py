"""Fetch publicly accessible CMU course resources for personal study only."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote
from urllib.request import Request, urlopen
import json
import time

HOST = "llmsystem.github.io"
SYLLABUS = "https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/"
HOMEWORK = "https://llmsystem.github.io/llmsystemhomework/"
OUT = Path(__file__).resolve().parent / "local-materials"

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)

def allowed(url):
    p = urlparse(url)
    return p.scheme == "https" and p.netloc == HOST and (
        p.path.startswith("/llmsystem2026fall/") or
        p.path.startswith("/llmsystemhomework/")
    )

def download(url):
    if not allowed(url):
        raise ValueError("Off-site resource")
    req = Request(url, headers={"User-Agent": "Personal course study downloader"})
    with urlopen(req, timeout=30) as response:
        if not allowed(response.geturl()):
            raise ValueError("Off-site redirect")
        return response.read()

def links(url, body):
    p = Links()
    p.feed(body.decode("utf-8", errors="replace"))
    return sorted({urljoin(url, href) for href in p.hrefs})

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "slides").mkdir(exist_ok=True)
    (OUT / "assignments").mkdir(exist_ok=True)
    manifest = {"sources": [], "links": [], "downloaded": [], "failed": []}
    pages = [(SYLLABUS, OUT / "syllabus.html"),
             (HOMEWORK, OUT / "assignments" / "index.html"),
             ("https://llmsystem.github.io/llmsystem2026fall/docs/Projects/", OUT / "projects.html")]
    pages += [(f"{HOMEWORK}assignment_{i}/", OUT / "assignments" / f"hw{i}.html") for i in range(1, 8)]
    all_links = set()
    for url, target in pages:
        try:
            body = download(url)
            target.write_bytes(body)
            all_links.update(links(url, body))
            manifest["sources"].append(url)
            manifest["downloaded"].append(str(target.relative_to(OUT)))
        except Exception as exc:
            manifest["failed"].append({"url": url, "error": str(exc)})
        time.sleep(0.25)
    for url in sorted(all_links):
        if not allowed(url) or not urlparse(url).path.lower().endswith(".pdf"):
            continue
        try:
            name = Path(unquote(urlparse(url).path)).name
            target = OUT / "slides" / name
            body = download(url)
            if not body.startswith(b"%PDF-"):
                raise ValueError("Response is not a PDF")
            target.write_bytes(body)
            manifest["downloaded"].append(str(target.relative_to(OUT)))
        except Exception as exc:
            manifest["failed"].append({"url": url, "error": str(exc)})
        time.sleep(0.25)
    manifest["links"] = sorted(all_links)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Downloaded {len(manifest['downloaded'])} files; {len(manifest['failed'])} failures. See {OUT / 'manifest.json'}.")

if __name__ == "__main__":
    main()
