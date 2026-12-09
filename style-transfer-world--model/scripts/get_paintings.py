"""Download public-domain paintings from the Art Institute of Chicago's open API into data/paintings.

  uv run scripts/get_paintings.py                 # 600 paintings, 843 px wide
  uv run scripts/get_paintings.py --count 1500

The design calls for a few hundred to two thousand paintings: the decoder must
learn to draw painted textures, and validation needs held-out styles. The museum
releases images of public-domain works under CC0 (check its Open Access terms); this
script only takes works the API marks `is_public_domain`, keeps the "Painting" type,
waits a second between requests as the API asks, and writes SOURCES.csv with the title,
artist and id of every image. Any folder of images works just as well: drop your own
into data/paintings.
"""

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.artic.edu/api/v1/artworks/search"
IIIF = "https://www.artic.edu/iiif/2/{image_id}/full/{width},/0/default.jpg"
HEADERS = {"AIC-User-Agent": "style-transfer-world-model (research script)", "User-Agent": "style-transfer-world-model"}


def get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def search(page: int, limit: int = 100) -> dict:
    """One page of the API's search for public-domain paintings, as parsed JSON."""
    q = {
        "q": "painting",
        "query[term][is_public_domain]": "true",
        "fields": "id,title,artist_title,image_id,artwork_type_title,is_public_domain",
        "page": str(page),
        "limit": str(limit),
    }
    return json.loads(get(API + "?" + urllib.parse.urlencode(q)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=600)
    p.add_argument("--out", default="data/paintings")
    p.add_argument("--width", type=int, default=843, help="843 is the size the museum caches")
    p.add_argument("--delay", type=float, default=1.0, help="seconds between requests (the API asks for >= 1)")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sources = out / "SOURCES.csv"
    seen = set()
    if sources.exists():
        with open(sources) as f:
            seen = {row["id"] for row in csv.DictReader(f)}
    new_file = not sources.exists()
    have = len(list(out.glob("aic-*.jpg")))
    page = 1
    with open(sources, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "title", "artist", "file", "url"])
        if new_file:
            w.writeheader()
        while have < a.count and page * 100 <= 10_000:  # the search API stops at 10,000 results
            res = search(page)
            time.sleep(a.delay)
            items = res.get("data", [])
            if not items:
                break
            for it in items:
                if have >= a.count:
                    break
                if not it.get("image_id") or not it.get("is_public_domain") or it.get("artwork_type_title") != "Painting":
                    continue
                if str(it["id"]) in seen:
                    continue
                url = IIIF.format(image_id=it["image_id"], width=a.width)
                dst = out / f"aic-{it['id']}.jpg"
                try:
                    dst.write_bytes(get(url))
                except Exception as e:  # one bad image should not stop the download
                    print(f"skipped {it['id']}: {e}")
                    time.sleep(a.delay)
                    continue
                w.writerow({"id": it["id"], "title": it.get("title", ""), "artist": it.get("artist_title", ""),
                            "file": dst.name, "url": url})
                seen.add(str(it["id"]))
                have += 1
                print(f"\r{have}/{a.count} paintings", end="", flush=True)
                time.sleep(a.delay)
            page += 1
    print(f"\n{have} paintings in {out} (sources in {sources})")


if __name__ == "__main__":
    main()
