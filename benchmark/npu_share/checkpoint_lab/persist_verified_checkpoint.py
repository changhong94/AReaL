"""Persist a frozen CRIU image tree and independently verify its contents."""

import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor

CHUNK = 4 * 1024 * 1024


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_file(path, expected_size, expected_digest):
    actual = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            actual.update(block)
    if path.stat().st_size != expected_size or actual.digest() != expected_digest:
        raise OSError(f"Checkpoint readback failed for {path}")


def persist_verified_checkpoint(source, destination, log):
    """Source must remain frozen. Publish only after readback and fsync."""
    started = time.monotonic()
    if destination.exists():
        raise FileExistsError(destination)
    partial = destination.with_name(destination.name + ".incomplete")
    partial.mkdir()
    files = []
    directories = [partial]
    for entry in source.rglob("*"):
        relative = entry.relative_to(source)
        if entry.is_symlink():
            raise ValueError(f"Unexpected checkpoint symlink: {entry}")
        if entry.is_dir():
            directory = partial / relative
            directory.mkdir(parents=True, exist_ok=True)
            directories.append(directory)
        elif entry.is_file():
            files.append((entry.stat().st_size, relative))
        else:
            raise ValueError(f"Unexpected checkpoint entry: {entry}")

    checks = []
    with ThreadPoolExecutor(max_workers=1) as reader:
        for size, relative in sorted(files, key=lambda item: (-item[0], item[1])):
            target = partial / relative
            digest = hashlib.sha256()
            with (source / relative).open("rb") as src, target.open("xb") as dst:
                for block in iter(lambda: src.read(CHUNK), b""):
                    digest.update(block)
                    dst.write(block)
                dst.flush()
                os.fsync(dst.fileno())
            checks.append(reader.submit(verify_file, target, size, digest.digest()))
        written = time.monotonic()
        log("disk_files_synced", seconds=written - started)
        for check in checks:
            check.result()

    for directory in sorted(directories, key=lambda path: -len(path.parts)):
        sync_directory(directory)
    partial.rename(destination)
    sync_directory(destination.parent)
    ended = time.monotonic()
    log(
        "disk_copy_verified",
        files=len(files),
        bytes=sum(size for size, _ in files),
        seconds=ended - started,
        after_write_seconds=ended - written,
    )
