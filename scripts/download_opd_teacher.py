#!/usr/bin/env python3
"""Resumable, SHA-256-verified multi-connection downloader for external pretrained models.

Downloads flat, human-readable HuggingFace / ModelScope files directly into the
repository's dedicated git-ignored `models/` hierarchy (never into `.cache/`):

  models/teachers/<org>/<name>/    (default; e.g. models/teachers/openbmb/MiniCPM5-2B/)
  models/reward/<org>/<name>/      (when `--category reward`)

Both HuggingFace endpoints (`hf-mirror.com`, `huggingface.co`, custom proxies) and
ModelScope (`--source modelscope`) write to the exact same directory. Temporary chunk
files live under `<target>/_tmp/` and are removed automatically once verified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from urllib.error import HTTPError
from urllib.parse import quote, urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = ROOT / "models"
DEFAULT_REPO = "openbmb/MiniCPM5-2B"
DEFAULT_ENDPOINT = "https://hf-mirror.com"
FALLBACK_ENDPOINT = "https://huggingface.co"
DEFAULT_IGNORE = ("*.gguf", "*.mlx*", "*original/*")
USER_AGENT = "Instinct-Model-Downloader/2.0"


def resolve_target_dir(
    repo: str,
    *,
    category: str = "teachers",
    models_root: Path = DEFAULT_MODELS_DIR,
    out_dir: Path | None = None,
) -> Path:
    """Resolve canonical flat model directory: `models/<category>/<org>/<name>`."""
    if out_dir is not None:
        return out_dir if out_dir.is_absolute() else (ROOT / out_dir)
    parts = [p for p in repo.strip().strip("/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid repo identifier: {repo!r}")
    return models_root / category / Path(*parts)


def _fmt_eta(seconds: float) -> str:
    if seconds < 0 or seconds > 86400 * 7:
        return "--"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


class _StripCrossHostAuthRedirect(HTTPRedirectHandler):
    """Strip Authorization headers when following redirects to a different host (e.g. S3/CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = urlparse(req.full_url).netloc.lower()
            new_host = urlparse(newurl).netloc.lower()
            if old_host != new_host:
                new_req.remove_header("Authorization")
                new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _make_opener(proxy: str | None):
    handlers: list = [_StripCrossHostAuthRedirect()]
    if proxy:
        handlers.append(ProxyHandler({"http": proxy, "https": proxy}))
    return build_opener(*handlers)


def _headers_for_url(
    url: str,
    *,
    auth_hosts: set[str],
    token: str | None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if token and urlparse(url).netloc.lower() in auth_hosts:
        headers["Authorization"] = f"Bearer {token}"
    if extra:
        headers.update(extra)
    return headers


def _replace_with_retry(src: Path, dst: Path, attempts: int = 12) -> None:
    """Retry atomic replace to ride out transient Windows Defender file locks."""
    for att in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if att + 1 >= attempts:
                raise
            time.sleep(min(0.5, 0.05 * (att + 1)))


def _safe_dest_path(target_dir: Path, rel: str) -> Path:
    """Resolve `rel` strictly inside `target_dir`, blocking traversal or absolute paths."""
    if not rel or "\x00" in rel or "\\" in rel:
        raise ValueError(f"Unsafe remote repository file path: {rel!r}")
    rel_p = Path(rel)
    if rel_p.is_absolute() or any(part in ("..", "") for part in rel_p.parts):
        raise ValueError(f"Path traversal blocked for remote file: {rel!r}")
    root_res = target_dir.resolve()
    dest_res = (root_res / rel_p).resolve()
    if not dest_res.is_relative_to(root_res) or dest_res == root_res:
        raise ValueError(f"Remote file escapes target directory: {rel!r}")
    return target_dir / rel_p


def _extract_file_size(entry: dict) -> int | None:
    """Return declared byte size, distinguishing true 0-byte files from absent metadata."""
    lfs = entry.get("lfs") or {}
    if isinstance(lfs, dict) and lfs.get("size") is not None:
        return int(lfs["size"])
    if entry.get("size") is not None:
        return int(entry["size"])
    return None


def _is_file_present(dest: Path, expected_size: int | None) -> bool:
    if not dest.is_file() or expected_size is None:
        return False
    return dest.stat().st_size == expected_size


def _should_ignore(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(path, pat) for pat in patterns)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb", buffering=16 * 1024 * 1024) as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_repo_info(
    opener,
    repo: str,
    revision: str,
    endpoints: list[str],
    token: str | None,
) -> tuple[str, str, list[dict]]:
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last_err: Exception | None = None
    for ep in endpoints:
        for att in range(1, 4):
            try:
                info_url = f"{ep}/api/models/{repo}/revision/{quote(revision, safe='')}"
                with opener.open(Request(info_url, headers=headers), timeout=25) as r:
                    info = json.loads(r.read().decode("utf-8"))
                commit_sha = str(info.get("sha") or revision)
                tree_url = f"{ep}/api/models/{repo}/tree/{quote(commit_sha, safe='')}?recursive=1"
                with opener.open(Request(tree_url, headers=headers), timeout=25) as r:
                    tree = json.loads(r.read().decode("utf-8"))
                files = [it for it in tree if it.get("type") == "file"]
                return ep, commit_sha, files
            except Exception as exc:
                last_err = exc
                print(f"[meta] {ep} (try {att}/3) failed: {type(exc).__name__}: {exc}", flush=True)
                if att < 3:
                    time.sleep(2.0 * att)
    raise RuntimeError(f"Failed to query repo metadata for {repo}: {last_err}")


def _download_small_file(
    opener,
    urls: list[str],
    dest: Path,
    tmp_dir: Path,
    expected_size: int | None,
    token: str | None,
    timeout: int,
) -> None:
    safe_name = dest.name.replace("/", "_")
    tmp = tmp_dir / f"{safe_name}.part"
    auth_hosts = {urlparse(u).netloc.lower() for u in urls}
    max_read = (expected_size + 1) if (expected_size is not None and expected_size >= 0) else (64 * 1024 * 1024 + 1)
    last_err: Exception | None = None
    for att in range(6):
        u = urls[att % len(urls)]
        try:
            headers = _headers_for_url(u, auth_hosts=auth_hosts, token=token)
            with opener.open(Request(u, headers=headers), timeout=timeout) as r:
                data = r.read(max_read)
            if expected_size is not None:
                if len(data) != expected_size:
                    raise IOError(f"size mismatch {len(data)} != {expected_size}")
            elif len(data) >= max_read:
                raise IOError(f"small-file response exceeded safety cap ({max_read - 1} bytes)")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(data)
            _replace_with_retry(tmp, dest)
            return
        except Exception as exc:
            last_err = exc
            time.sleep(min(8.0, 1.5 * (att + 1)))
    raise RuntimeError(f"Failed downloading {dest.name}: {last_err}")


def _download_large_resumable(
    opener,
    urls: list[str],
    dest: Path,
    tmp_dir: Path,
    total_size: int,
    expected_sha256: str,
    *,
    label: str,
    workers: int,
    piece_mb: int,
    timeout: int,
    token: str | None,
) -> None:
    """Chunk-bitmap resumable parallel HTTP Range downloader with SHA-256 verification."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    safe_name = label.replace("/", "__").replace("\\", "__")
    part = tmp_dir / f"{safe_name}.part"
    state_file = tmp_dir / f"{safe_name}.chunks.json"
    piece = max(1, piece_mb) * 1024 * 1024
    ranges = [(s, min(total_size - 1, s + piece - 1)) for s in range(0, total_size, piece)]
    n_pieces = len(ranges)

    done_set: set[int] = set()
    if part.exists() and part.stat().st_size == total_size and state_file.exists():
        try:
            st = json.loads(state_file.read_text(encoding="utf-8"))
            if st.get("size") == total_size and st.get("piece") == piece and st.get("sha256") == expected_sha256:
                done_set = {int(i) for i in st.get("done", []) if 0 <= int(i) < n_pieces}
        except Exception:
            done_set = set()
    else:
        with part.open("wb") as f:
            f.truncate(total_size)

    resumed_bytes = sum(ranges[i][1] - ranges[i][0] + 1 for i in done_set)
    pending = [i for i in range(n_pieces) if i not in done_set]
    print(
        f"[dl] {label}: {total_size/1e9:.2f} GB ({n_pieces} x {piece_mb} MiB chunks, "
        f"{len(done_set)} resumed [{resumed_bytes/1e9:.2f} GB], {len(pending)} remaining, {workers} workers)",
        flush=True,
    )

    auth_hosts = {urlparse(u).netloc.lower() for u in urls}
    origin_url_set = set(urls)
    url_lock = threading.Lock()
    active_urls = list(urls)
    probe_len = min(262144, total_size)

    def _probe_urls() -> list[str]:
        for u in urls:
            try:
                t0 = time.perf_counter()
                h = _headers_for_url(
                    u,
                    auth_hosts=auth_hosts,
                    token=token,
                    extra={"Range": f"bytes=0-{probe_len - 1}"},
                )
                with opener.open(Request(u, headers=h), timeout=20) as r:
                    status = r.getcode()
                    if status != 206:
                        print(
                            f"[probe] {urlparse(u).netloc} returned HTTP {status} instead of 206 Partial Content; skipping cache",
                            flush=True,
                        )
                        continue
                    probe_data = r.read(probe_len + 1)
                dt = max(time.perf_counter() - t0, 1e-6)
                final_url = r.geturl()
                print(
                    f"[probe] {urlparse(u).netloc} -> {urlparse(final_url).netloc} "
                    f"({len(probe_data)/1024:.0f} KiB in {dt:.2f}s, {len(probe_data)/dt/1e6:.2f} MB/s)",
                    flush=True,
                )
                if len(probe_data) == probe_len:
                    return [final_url] + [x for x in urls if x != final_url]
            except Exception as exc:
                print(f"[probe] {u} failed: {type(exc).__name__}: {exc}", flush=True)
        return list(urls)

    if pending:
        active_urls = _probe_urls()

    lock = threading.Lock()
    wire_bytes = [0]
    done_bytes = [resumed_bytes]
    t_start = time.perf_counter()
    last_log = [t_start]
    last_save = [len(done_set)]

    def _save_state_unlocked() -> None:
        tmp_s = state_file.with_suffix(".json.tmp")
        tmp_s.write_text(
            json.dumps({"size": total_size, "piece": piece, "sha256": expected_sha256, "done": sorted(done_set)}),
            encoding="utf-8",
        )
        _replace_with_retry(tmp_s, state_file)

    if pending:
        fh = part.open("r+b")
        try:
            def _fetch_piece(idx: int) -> None:
                s, e = ranges[idx]
                want = e - s + 1
                expected_prefix = f"bytes {s}-{e}/"
                last_err: Exception | None = None
                for att in range(10):
                    with url_lock:
                        u = active_urls[att % len(active_urls)]
                    try:
                        h = _headers_for_url(
                            u,
                            auth_hosts=auth_hosts,
                            token=token,
                            extra={"Range": f"bytes={s}-{e}"},
                        )
                        with opener.open(Request(u, headers=h), timeout=timeout) as r:
                            status = r.getcode()
                            if status != 206:
                                raise IOError(f"expected HTTP 206 for Range {s}-{e}, got {status}")
                            content_range = r.headers.get("Content-Range", "")
                            if content_range and not content_range.startswith(expected_prefix):
                                raise IOError(f"unexpected Content-Range {content_range!r} (expected {expected_prefix}*)")
                            data = r.read(want + 1)
                        if len(data) != want:
                            raise IOError(f"range read length {len(data)} != {want}")
                        with lock:
                            fh.seek(s)
                            fh.write(data)
                            done_set.add(idx)
                            wire_bytes[0] += want
                            done_bytes[0] += want
                            if len(done_set) - last_save[0] >= 4 or len(done_set) == n_pieces:
                                fh.flush()
                                _save_state_unlocked()
                                last_save[0] = len(done_set)
                            now = time.perf_counter()
                            if now - last_log[0] >= 3.0 or len(done_set) == n_pieces:
                                elapsed = max(now - t_start, 1e-6)
                                spd = wire_bytes[0] / elapsed
                                rem_b = total_size - done_bytes[0]
                                eta = rem_b / spd if spd > 0 else -1.0
                                pct = 100.0 * done_bytes[0] / total_size
                                print(
                                    f"  [{label}] {len(done_set):3d}/{n_pieces} | "
                                    f"{done_bytes[0]/1e9:.2f}/{total_size/1e9:.2f} GB ({pct:5.1f}%) | "
                                    f"{spd/1e6:5.2f} MB/s | ETA {_fmt_eta(eta)}",
                                    flush=True,
                                )
                                last_log[0] = now
                        return
                    except HTTPError as exc:
                        last_err = exc
                        # Drop expired presigned CDN URL so subsequent attempts re-resolve cleanly.
                        if exc.code in (401, 403) and u not in origin_url_set:
                            with url_lock:
                                if u in active_urls:
                                    refreshed = _probe_urls()
                                    active_urls[:] = refreshed
                        time.sleep(min(10.0, 1.5 * (att + 1)))
                    except Exception as exc:
                        last_err = exc
                        time.sleep(min(10.0, 1.5 * (att + 1)))
                raise RuntimeError(f"chunk {idx} ({s}-{e}) failed after 10 tries: {last_err}")

            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                futs = [ex.submit(_fetch_piece, idx) for idx in pending]
                for fut in as_completed(futs):
                    fut.result()
        finally:
            try:
                with lock:
                    fh.flush()
                    if len(done_set) != last_save[0]:
                        _save_state_unlocked()
                        last_save[0] = len(done_set)
            finally:
                fh.close()

    if expected_sha256:
        print(f"[verify] Computing SHA-256 for {label}...", flush=True)
        got = _sha256_file(part)
        if got != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {label}: got {got}, expected {expected_sha256}")
        print(f"[verify] SHA-256 OK ({got[:16]}...)", flush=True)

    dest.parent.mkdir(parents=True, exist_ok=True)
    _replace_with_retry(part, dest)
    state_file.unlink(missing_ok=True)


def _download_via_modelscope(repo: str, target_dir: Path) -> None:
    try:
        from modelscope.hub.snapshot_download import snapshot_download as ms_download
    except ImportError as exc:
        raise RuntimeError(
            "ModelScope source requested, but `modelscope` is not installed. "
            "Install it first with: pip install modelscope"
        ) from exc
    ms_repo = "OpenBMB/MiniCPM5-2B" if repo.lower() == "openbmb/minicpm5-2b" else repo
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[modelscope] Downloading {ms_repo} -> {target_dir} ...", flush=True)
    ms_download(
        ms_repo,
        local_dir=str(target_dir),
        ignore_file_pattern=list(DEFAULT_IGNORE),
    )
    manifest = {
        "repo": repo,
        "modelscope_repo": ms_repo,
        "source": "modelscope",
        "target_dir": str(target_dir),
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files": sorted(
            (
                {
                    "path": p.relative_to(target_dir).as_posix(),
                    "size": p.stat().st_size,
                }
                for p in target_dir.rglob("*")
                if p.is_file() and not p.name.startswith("download_manifest") and "_tmp" not in p.parts
            ),
            key=lambda item: item["path"],
        ),
    }
    tmp_m = target_dir / "download_manifest.json.tmp"
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _replace_with_retry(tmp_m, target_dir / "download_manifest.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=DEFAULT_REPO, help="HuggingFace/ModelScope repo ID (default: openbmb/MiniCPM5-2B)")
    ap.add_argument("--revision", default="main", help="Git revision / branch (default: main)")
    ap.add_argument("--category", choices=["teachers", "reward"], default="teachers", help="Subdirectory under models/ (default: teachers)")
    ap.add_argument("--out-dir", "--local-dir", dest="out_dir", type=Path, default=None, help="Override target directory (default: models/<category>/<org>/<name>)")
    ap.add_argument("--source", choices=["hf", "modelscope"], default="hf", help="Download source: hf (uses --endpoint) or modelscope (fast CN CDN)")
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", DEFAULT_ENDPOINT), help="Primary HF endpoint (default: https://hf-mirror.com)")
    ap.add_argument("--allow-hf-fallback", action="store_true", help="Also try https://huggingface.co if primary endpoint fails")
    ap.add_argument("--proxy", default=os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or "", help="Optional HTTP/HTTPS proxy URL, e.g. http://127.0.0.1:7890")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN") or "", help="Optional HF access token")
    ap.add_argument("--workers", type=int, default=16, help="Parallel Range connections for large files (default: 16)")
    ap.add_argument("--piece-mb", type=int, default=16, help="Chunk size in MiB for resumable download (default: 16)")
    ap.add_argument("--timeout", type=int, default=60, help="Per-chunk socket timeout in seconds (default: 60)")
    ap.add_argument("--verify-existing", action="store_true", help="Re-hash SHA-256 of already-present large LFS files")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved files, sizes, and target folder without downloading")
    args = ap.parse_args()

    target_dir = resolve_target_dir(args.repo, category=args.category, out_dir=args.out_dir)
    print(f"Repo       : {args.repo} (rev={args.revision})")
    print(f"Target Dir : {target_dir}")

    if args.source == "modelscope":
        if args.dry_run:
            print(f"[DRY-RUN] Would download {args.repo} via ModelScope into {target_dir}")
            return
        _download_via_modelscope(args.repo, target_dir)
        print(f"\n[DONE] Saved via ModelScope to: {target_dir}")
        print(f"  OPD flag (auto-resolved): --teacher_model {args.repo} --local_files_only 1")
        return

    endpoints = [args.endpoint.rstrip("/")]
    if args.allow_hf_fallback and FALLBACK_ENDPOINT not in endpoints:
        endpoints.append(FALLBACK_ENDPOINT)

    opener = _make_opener(args.proxy.strip() or None)
    token = args.token.strip() or None
    print(f"Endpoints  : {endpoints}")
    print(f"Proxy      : {args.proxy or '(system/none)'}")

    meta_ep, commit_sha, files = _fetch_repo_info(opener, args.repo, args.revision, endpoints, token)
    kept = [f for f in files if not _should_ignore(str(f["path"]), DEFAULT_IGNORE)]
    total_bytes = sum(int((f.get("lfs") or {}).get("size") or f.get("size") or 0) for f in kept)
    print(f"Commit     : {commit_sha} (via {meta_ep}) | {len(kept)} files | {total_bytes/1e9:.2f} GB total")

    for f in kept:
        rel = str(f["path"])
        sz = _extract_file_size(f)
        dest = _safe_dest_path(target_dir, rel)
        status = "PRESENT" if _is_file_present(dest, sz) else "PENDING"
        sz_str = f"{sz/1e6:8.2f} MB" if sz is not None else "    ?    MB"
        print(f"  [{status:7s}] {rel:42s} {sz_str}")

    if args.dry_run:
        return

    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = target_dir / "_tmp"
    manifest_files: list[dict] = []

    for f in kept:
        rel = str(f["path"])
        lfs = f.get("lfs") or {}
        sz = _extract_file_size(f)
        sha256 = str(lfs.get("oid") or "")
        dest = _safe_dest_path(target_dir, rel)
        urls = [f"{ep}/{args.repo}/resolve/{commit_sha}/{quote(rel, safe='/')}" for ep in endpoints]

        need_dl = not _is_file_present(dest, sz)
        if not need_dl and args.verify_existing and sha256:
            print(f"[verify] Checking existing {rel}...", flush=True)
            if _sha256_file(dest) != sha256:
                print(f"[verify] Mismatch on {rel}; re-downloading.", flush=True)
                need_dl = True

        if need_dl:
            if sz is not None and sz >= 32 * 1024 * 1024:
                _download_large_resumable(
                    opener,
                    urls,
                    dest,
                    tmp_dir,
                    sz,
                    sha256,
                    label=rel,
                    workers=args.workers,
                    piece_mb=args.piece_mb,
                    timeout=args.timeout,
                    token=token,
                )
            else:
                _download_small_file(opener, urls, dest, tmp_dir, sz, token, args.timeout)
                print(f"[ok] {rel} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)

        manifest_files.append({
            "path": rel,
            "size": dest.stat().st_size,
            **({"sha256": sha256} if sha256 else {}),
        })

    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    manifest = {
        "repo": args.repo,
        "revision": commit_sha,
        "source": "hf",
        "meta_endpoint": meta_ep,
        "category": args.category,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_bytes": sum(x["size"] for x in manifest_files),
        "files": manifest_files,
    }
    tmp_m = target_dir / "download_manifest.json.tmp"
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _replace_with_retry(tmp_m, target_dir / "download_manifest.json")

    print(f"\n[DONE] {args.repo} verified & ready!")
    print(f"  Folder   : {target_dir}")
    print(f"  Manifest : {target_dir / 'download_manifest.json'}")
    print(f"  OPD flag : --teacher_model {args.repo} --local_files_only 1")


if __name__ == "__main__":
    main()
