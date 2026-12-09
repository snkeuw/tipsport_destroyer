"""On-demand TennisMyLife CSV synchronization with schema validation and atomic replacement."""

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd

from tennis_fair_pricer.data.ingest import REQUIRED_RAW_COLUMNS

TML_BASE_URL = "https://stats.tennismylife.org/data"


@dataclass(frozen=True)
class SyncFileSpec:
    """Descriptor for a remote TML CSV file and its local destination."""

    tour: Literal["ATP", "WTA"]
    kind: Literal["yearly", "ongoing"]
    url: str
    target_path: Path


@dataclass(frozen=True)
class SyncFileResult:
    """Per-file outcome returned by ``sync_tml_data``."""

    tour: str
    kind: str
    url: str
    target_path: Path
    status: Literal["updated", "unchanged", "dry_run_update", "skipped_missing", "empty_ongoing"]
    old_rows: int
    new_rows: int
    bytes_written: int


def build_tml_sync_specs(
    raw_dir: Path,
    tours: list[str],
    year: int,
    include_ongoing: bool = True,
    base_url: str = TML_BASE_URL,
) -> list[SyncFileSpec]:
    """Build remote-to-local file specifications for the requested tours and season."""
    root = base_url.rstrip("/")
    specs: list[SyncFileSpec] = []

    for tour in tours:
        tour_u: Literal["ATP", "WTA"] = "WTA" if tour.upper() == "WTA" else "ATP"
        if tour_u == "ATP":
            specs.append(
                SyncFileSpec(
                    tour="ATP",
                    kind="yearly",
                    url=f"{root}/{year}.csv",
                    target_path=raw_dir / "atp" / f"{year}.csv",
                )
            )
            if include_ongoing:
                specs.append(
                    SyncFileSpec(
                        tour="ATP",
                        kind="ongoing",
                        url=f"{root}/ongoing_tourneys.csv",
                        target_path=raw_dir / "atp" / "ongoing_tourneys.csv",
                    )
                )
        else:
            specs.append(
                SyncFileSpec(
                    tour="WTA",
                    kind="yearly",
                    url=f"{root}/{year}_wta.csv",
                    target_path=raw_dir / "wta" / f"{year}_wta.csv",
                )
            )
            if include_ongoing:
                specs.append(
                    SyncFileSpec(
                        tour="WTA",
                        kind="ongoing",
                        url=f"{root}/wta_ongoing_tourneys.csv",
                        target_path=raw_dir / "wta" / "wta_ongoing_tourneys.csv",
                    )
                )

    return specs


def _count_csv_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    return int(len(pd.read_csv(path, usecols=[0], low_memory=False)))


def _validate_csv_payload(content: bytes, spec: SyncFileSpec, existing_rows: int) -> int:
    stripped = content.lstrip()[:64].lower()
    if stripped.startswith(b"<!doctype") or stripped.startswith(b"<html"):
        raise ValueError(
            f"Remote response for '{spec.url}' returned HTML instead of a CSV payload."
        )

    try:
        df = pd.read_csv(io.BytesIO(content), low_memory=False)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV payload from '{spec.url}': {exc}") from exc

    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Remote CSV '{spec.url}' is missing required columns: {missing}"
        )

    new_rows = int(len(df))
    if spec.kind == "yearly" and existing_rows > 0 and new_rows < existing_rows:
        raise ValueError(
            f"Refusing to overwrite '{spec.target_path}' ({existing_rows} rows) with smaller "
            f"yearly file from '{spec.url}' ({new_rows} rows)."
        )
    return new_rows


def _atomic_write_bytes(target_path: Path, content: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.name + ".tmp")
    try:
        tmp_path.write_bytes(content)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _sync_single_file(
    client: httpx.Client,
    spec: SyncFileSpec,
    dry_run: bool,
    force: bool,
) -> SyncFileResult:
    exists = spec.target_path.is_file()
    old_rows = _count_csv_rows(spec.target_path) if exists else 0

    if not force and exists:
        head_resp = client.head(spec.url)
        if head_resp.status_code == 404:
            return SyncFileResult(
                tour=spec.tour,
                kind=spec.kind,
                url=spec.url,
                target_path=spec.target_path,
                status="skipped_missing",
                old_rows=old_rows,
                new_rows=old_rows,
                bytes_written=0,
            )
        if head_resp.status_code == 200:
            content_len = head_resp.headers.get("content-length")
            local_size = spec.target_path.stat().st_size
            if content_len is not None and content_len.isdigit() and int(content_len) == local_size:
                return SyncFileResult(
                    tour=spec.tour,
                    kind=spec.kind,
                    url=spec.url,
                    target_path=spec.target_path,
                    status="unchanged",
                    old_rows=old_rows,
                    new_rows=old_rows,
                    bytes_written=0,
                )

    get_resp = client.get(spec.url)
    if get_resp.status_code == 404:
        return SyncFileResult(
            tour=spec.tour,
            kind=spec.kind,
            url=spec.url,
            target_path=spec.target_path,
            status="skipped_missing",
            old_rows=old_rows,
            new_rows=old_rows,
            bytes_written=0,
        )
    get_resp.raise_for_status()

    content = get_resp.content
    new_rows = _validate_csv_payload(content, spec, existing_rows=old_rows)

    if exists and spec.target_path.read_bytes() == content:
        return SyncFileResult(
            tour=spec.tour,
            kind=spec.kind,
            url=spec.url,
            target_path=spec.target_path,
            status="unchanged",
            old_rows=old_rows,
            new_rows=new_rows,
            bytes_written=0,
        )

    is_empty_ongoing = spec.kind == "ongoing" and new_rows == 0
    if dry_run:
        return SyncFileResult(
            tour=spec.tour,
            kind=spec.kind,
            url=spec.url,
            target_path=spec.target_path,
            status="empty_ongoing" if is_empty_ongoing else "dry_run_update",
            old_rows=old_rows,
            new_rows=new_rows,
            bytes_written=0,
        )

    _atomic_write_bytes(spec.target_path, content)
    return SyncFileResult(
        tour=spec.tour,
        kind=spec.kind,
        url=spec.url,
        target_path=spec.target_path,
        status="empty_ongoing" if is_empty_ongoing else "updated",
        old_rows=old_rows,
        new_rows=new_rows,
        bytes_written=len(content),
    )


def sync_tml_data(
    raw_dir: Path,
    tours: list[str],
    year: int,
    include_ongoing: bool = True,
    dry_run: bool = False,
    force: bool = False,
    base_url: str = TML_BASE_URL,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> list[SyncFileResult]:
    """Download, schema-validate, and atomically store remote TML yearly and ongoing CSVs."""
    specs = build_tml_sync_specs(
        raw_dir=raw_dir,
        tours=tours,
        year=year,
        include_ongoing=include_ongoing,
        base_url=base_url,
    )
    if client is not None:
        return [_sync_single_file(client, spec, dry_run=dry_run, force=force) for spec in specs]

    with httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": "tennis-fair-pricer/0.1"},
    ) as managed_client:
        return [
            _sync_single_file(managed_client, spec, dry_run=dry_run, force=force)
            for spec in specs
        ]
