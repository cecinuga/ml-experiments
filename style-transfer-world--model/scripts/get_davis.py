"""Download a few DAVIS 2017 clips into data/train/videos. Standalone: needs only numpy and OpenCV.

  python scripts/get_davis.py                                  # 12 calm clips -> data/train/videos
  python scripts/get_davis.py --count 30                       # 30 clips: the 12 calm ones, then A to Z
  python scripts/get_davis.py --count 6 --out data/test/videos --exclude data/train/videos   # a test set
  python scripts/get_davis.py --list                           # names of all 90 clips

--count N makes sure the output folder holds N DAVIS clips, like get_paintings.py:
clips already there count, so running it again with a larger N only adds the
difference. It takes the 12 calm clips first, then the others in alphabetical order.
--exclude skips every clip already in the given folders, so a test set never shares a
clip with the training set.

DAVIS 2017 (Pont-Tuset et al., davischallenge.org) ships each clip as a folder
of 480p JPEG frames, all inside one zip of several hundred MB. A zip keeps its
table of contents at the very end, so this script reads that table with HTTP
range requests and then fetches only the bytes of the clips you ask for, a few
MB each. If the server won't do range requests, it downloads the whole zip once
into data/davis/ and reuses it next time.

The output is MJPG .avi, not mp4, on purpose: MJPG stores every frame as its own
JPEG. An mp4 codec predicts each frame from its neighbours, and its compression
artifacts change from frame to frame, which is a flicker of its own, and flicker
is what check_targets measures. DAVIS is for research use; see its site for terms.
"""

import argparse
import io
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
FPS = 24  # DAVIS frames are 24 fps
# Calm camera, natural scenes, little motion blur: good clips for a flicker test.
DEFAULT = ["bear", "blackswan", "boat", "camel", "car-shadow", "cows",
           "elephant", "flamingo", "goat", "mallard-water", "rhino", "train"]
BLOCK = 1 << 20
FRAME = re.compile(r"(?:^|/)JPEGImages/480p/([^/]+)/(\d+)\.jpg$")


class NoRanges(Exception):
    """The server does not answer HTTP Range requests."""


class RemoteZip(io.RawIOBase):
    """A read-only, seekable view of a file on an HTTP server, fetched in 1 MiB blocks with Range requests."""

    def __init__(self, url: str):
        self.url, self.pos, self.blocks = url, 0, {}
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            if r.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise NoRanges("server does not advertise byte ranges")
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def prefetch(self, start: int, end: int) -> None:
        """Fetch every missing block in [start, end) with one request."""
        first, last = start // BLOCK, min(end, self.size - 1) // BLOCK
        missing = [b for b in range(first, last + 1) if b not in self.blocks]
        if not missing:
            return
        lo, hi = missing[0] * BLOCK, min((missing[-1] + 1) * BLOCK, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            if r.status != 206:
                raise NoRanges(f"server answered {r.status} to a range request")
            data = r.read()
        for b in range(missing[0], missing[-1] + 1):
            self.blocks[b] = data[(b - missing[0]) * BLOCK:(b - missing[0] + 1) * BLOCK]

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        self.prefetch(self.pos, self.pos + n)
        out = bytearray()
        while len(out) < n:
            b, off = divmod(self.pos, BLOCK)
            chunk = self.blocks[b][off:off + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, buf) -> int:
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)


def open_zip(url: str, cache: Path) -> tuple[zipfile.ZipFile, RemoteZip | None]:
    """The zip read in place with Range requests or, if the server cannot do ranges, downloaded once into
    `cache`. Returns the zip and the remote reader (None when the zip is local)."""
    local = cache / url.rsplit("/", 1)[-1]
    if not local.exists():
        try:
            remote = RemoteZip(url)
            return zipfile.ZipFile(remote), remote
        except NoRanges as e:
            print(f"no range requests ({e}): downloading the whole zip once to {local}")
            cache.mkdir(parents=True, exist_ok=True)
            tmp = local.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
                total, done = int(r.headers.get("Content-Length", 0)), 0
                while chunk := r.read(BLOCK):
                    f.write(chunk)
                    done += len(chunk)
                    print(f"\r  {done / 2**20:.0f}/{total / 2**20:.0f} MiB", end="", flush=True)
            print()
            tmp.rename(local)
    return zipfile.ZipFile(local), None


def frames_by_sequence(zf: zipfile.ZipFile) -> dict[str, list[zipfile.ZipInfo]]:
    """The JPEG frames of every 480p sequence in the zip, in frame order."""
    seqs: dict[str, list[zipfile.ZipInfo]] = {}
    for info in zf.infolist():
        m = FRAME.search(info.filename)
        if m:
            seqs.setdefault(m.group(1), []).append(info)
    for infos in seqs.values():
        infos.sort(key=lambda i: int(FRAME.search(i.filename).group(2)))
    return seqs


def write_clip(zf: zipfile.ZipFile, infos: list[zipfile.ZipInfo], path: Path, fps: float, quality: int) -> int:
    """Write the frames to an MJPG .avi at this JPEG quality; returns the number of frames."""
    writer = None
    for info in infos:
        img = cv2.imdecode(np.frombuffer(zf.read(info), np.uint8), cv2.IMREAD_COLOR)
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            writer.set(cv2.VIDEOWRITER_PROP_QUALITY, quality)
        writer.write(img)
    writer.release()
    return len(infos)


def pick_by_count(available: list[str], have: set[str], count: int) -> list[str]:
    """The clips to download so that `count` clips are on disk: the calm DEFAULT ones first, then the rest
    alphabetically, skipping the ones in `have` (which already count towards the total)."""
    order = [s for s in DEFAULT if s in available] + sorted(s for s in available if s not in DEFAULT)
    missing = count - len(have)
    return [s for s in order if s not in have][:max(missing, 0)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_mutually_exclusive_group()
    which.add_argument("--sequences", nargs="+", default=None, help="DAVIS clip names (default: 12 calm ones)")
    which.add_argument("--count", type=int, default=None,
                       help="how many clips the output folder should hold (the 12 calm ones first, then A to Z)")
    p.add_argument("--out", default="data/train/videos")
    p.add_argument("--exclude", nargs="+", default=[], metavar="DIR",
                   help="skip clips already in these folders (e.g. data/train/videos when building a test set)")
    p.add_argument("--url", default=URL)
    p.add_argument("--cache", default="data/davis", help="where the whole zip goes if ranges don't work")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality of each stored frame")
    p.add_argument("--list", action="store_true", help="print the available clip names and exit")
    args = p.parse_args()

    zf, remote = open_zip(args.url, Path(args.cache))
    seqs = frames_by_sequence(zf)
    if args.list:
        print(" ".join(sorted(seqs)))
        return
    out = Path(args.out)
    excluded = {s for s in seqs if any((Path(d) / f"davis-{s}.avi").exists() for d in args.exclude)}
    if args.count is not None:
        if args.count < 1:
            sys.exit("--count must be at least 1")
        have = {s for s in seqs if (out / f"davis-{s}.avi").exists()}
        names = pick_by_count([s for s in seqs if s not in excluded], have, args.count)
        if args.count > len(seqs) - len(excluded):
            print(f"this zip has {len(seqs) - len(excluded)} clips left after --exclude: fetching all of them, "
                  f"not {args.count}")
        print(f"{len(have)} DAVIS clips already in {out}, {len(names)} to fetch"
              + (f" ({len(excluded)} excluded: already in {', '.join(args.exclude)})" if excluded else ""))
    else:
        names = args.sequences or DEFAULT
        unknown = [s for s in names if s not in seqs]
        if unknown:
            sys.exit(f"not in this zip: {', '.join(unknown)}. Run with --list to see the names.")
        clash = [s for s in names if s in excluded]
        if clash:
            sys.exit(f"already in {', '.join(args.exclude)} (--exclude): {', '.join(clash)}")

    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = out / f"davis-{name}.avi"
        if path.exists():
            print(f"{path} exists, skipped")
            continue
        infos = seqs[name]
        if remote is not None:  # one request for the whole clip instead of one per frame
            start = min(i.header_offset for i in infos)
            end = max(i.header_offset + i.compress_size for i in infos) + 1024
            remote.prefetch(start, end)
        n = write_clip(zf, infos, path, FPS, args.quality)
        print(f"{path}: {n} frames")


if __name__ == "__main__":
    main()
