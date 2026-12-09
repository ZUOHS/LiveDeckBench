import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def install(destination):
    root = Path(__file__).resolve().parents[2]
    profile = yaml.safe_load((root / "configs/runtime/evaluation.yaml").read_text())
    expected = {item["path"]: item["sha256"] for item in profile["fonts"]["files"]}
    sources = json.loads((root / "configs/font-sources.json").read_text())
    if {name for item in sources for name in item["files"]} != set(expected):
        raise ValueError("Font download sources do not match the runtime profile")
    destination.mkdir(parents=True, exist_ok=True)
    for source in sources:
        if all(digest(destination / name) == expected[name] for name in source["files"]):
            continue
        with tempfile.TemporaryDirectory(prefix=".fonts-", dir=destination.parent) as temporary:
            work = Path(temporary)
            archive = work / "download"
            print("Downloading " + source["url"], flush=True)
            request = urllib.request.Request(source["url"], headers={"User-Agent": "LiveDeckBench"})
            with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
            if source["format"] == "deb":
                subprocess.run(["dpkg-deb", "--extract", str(archive), str(work / "unpacked")], check=True)
            for name, member in source["files"].items():
                staged = work / name
                if source["format"] == "raw":
                    shutil.copyfile(archive, staged)
                elif source["format"] == "zip":
                    with zipfile.ZipFile(archive) as package:
                        staged.write_bytes(package.read(member))
                elif source["format"] == "deb":
                    shutil.copyfile(work / "unpacked" / member, staged)
                else:
                    raise ValueError("Unsupported font source format: " + source["format"])
                if digest(staged) != expected[name]:
                    raise ValueError("Downloaded font differs from the fixed runtime version: " + name)
                os.replace(staged, destination / name)
    print(f"Installed {len(expected)} fixed fonts in {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, default=Path(__file__).resolve().parents[2] / "assets/fonts")
    install(parser.parse_args().destination)
