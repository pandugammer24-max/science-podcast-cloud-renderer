"""Cloudflare R2 / S3-compatible media upload, download, multipart transfer, presigned URL, and cleanup."""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from common import CONFIG_DIR, get_logger, get_secret, load_editing_settings, save_json, set_secret

logger = get_logger("upload_media")


class CloudStorageClient:
    """Wrapper over Cloudflare R2 / S3-compatible storage with multipart & presigned URL support."""

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        bucket_name: Optional[str] = None,
        access_key_id: Optional[str] = None,
        secret_access_key: Optional[str] = None,
        region: Optional[str] = None,
    ) -> None:
        settings = load_editing_settings().get("cloud", {})
        self.endpoint_url = (
            endpoint_url or os.environ.get("R2_ENDPOINT_URL", "") or settings.get("endpoint_url", "")
        ).strip()
        self.bucket_name = (
            bucket_name or os.environ.get("R2_BUCKET_NAME", "") or settings.get("bucket_name", "")
        ).strip()
        self.region = (region or os.environ.get("R2_REGION", "") or settings.get("region", "auto")).strip() or "auto"
        self.access_key_id = access_key_id or get_secret("r2_access_key_id", "R2_ACCESS_KEY_ID")
        self.secret_access_key = secret_access_key or get_secret("r2_secret_access_key", "R2_SECRET_ACCESS_KEY")

        if not self.endpoint_url or not self.bucket_name:
            raise ValueError("Cloud storage endpoint_url and bucket_name must be configured.")
        if not self.access_key_id or not self.secret_access_key:
            raise ValueError("Cloud storage access_key_id and secret_access_key must be configured in keyring or env.")

        self.s3 = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=self.access_key_id,
            aws_secret_access_key=self.secret_access_key,
            region_name=self.region,
            config=BotoConfig(signature_version="s3v4", retries={"max_attempts": 5, "mode": "standard"}),
        )
        self.transfer_config = TransferConfig(
            multipart_threshold=8 * 1024 * 1024,
            multipart_chunksize=8 * 1024 * 1024,
            max_concurrency=4,
            use_threads=True,
        )

    def test_connection(self) -> dict[str, Any]:
        self.s3.head_bucket(Bucket=self.bucket_name)
        resp = self.s3.list_objects_v2(Bucket=self.bucket_name, MaxKeys=5)
        return {
            "ok": True,
            "bucket": self.bucket_name,
            "endpoint": self.endpoint_url,
            "sample_keys": [o["Key"] for o in resp.get("Contents", [])],
        }

    def upload_file(
        self,
        local_path: Path,
        remote_key: str,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]:
        local_path = Path(local_path).resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"File to upload not found: {local_path}")
        total = local_path.stat().st_size
        transferred = 0

        def _cb(bytes_amount: int) -> None:
            nonlocal transferred
            transferred += bytes_amount
            if progress_cb:
                progress_cb(transferred, total)

        logger.info("Uploading %s (%d bytes) -> s3://%s/%s", local_path.name, total, self.bucket_name, remote_key)
        self.s3.upload_file(
            str(local_path),
            self.bucket_name,
            remote_key,
            Config=self.transfer_config,
            Callback=_cb,
        )
        head = self.s3.head_object(Bucket=self.bucket_name, Key=remote_key)
        return {
            "bucket": self.bucket_name,
            "key": remote_key,
            "size_bytes": head.get("ContentLength", total),
            "etag": head.get("ETag", "").strip('"'),
        }

    def download_file(
        self,
        remote_key: str,
        local_path: Path,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Path:
        local_path = Path(local_path).resolve()
        local_path.parent.mkdir(parents=True, exist_ok=True)
        head = self.s3.head_object(Bucket=self.bucket_name, Key=remote_key)
        total = int(head.get("ContentLength", 0))
        transferred = 0

        def _cb(bytes_amount: int) -> None:
            nonlocal transferred
            transferred += bytes_amount
            if progress_cb:
                progress_cb(transferred, total)

        logger.info("Downloading s3://%s/%s -> %s", self.bucket_name, remote_key, local_path)
        self.s3.download_file(
            self.bucket_name,
            remote_key,
            str(local_path),
            Config=self.transfer_config,
            Callback=_cb,
        )
        return local_path

    def object_exists(self, remote_key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket_name, Key=remote_key)
            return True
        except ClientError:
            return False

    def create_presigned_url(self, remote_key: str, expires_in: int = 3600) -> str:
        return self.s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket_name, "Key": remote_key},
            ExpiresIn=expires_in,
        )

    def list_prefix(self, prefix: str) -> list[dict[str, Any]]:
        paginator = self.s3.get_paginator("list_objects_v2")
        items: list[dict[str, Any]] = []
        for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix):
            for obj in page.get("Contents", []):
                items.append({"key": obj["Key"], "size": obj["Size"]})
        return items

    def delete_prefix(self, prefix: str) -> int:
        items = self.list_prefix(prefix)
        if not items:
            return 0
        for i in range(0, len(items), 1000):
            batch = [{"Key": it["key"]} for it in items[i : i + 1000]]
            self.s3.delete_objects(Bucket=self.bucket_name, Delete={"Objects": batch})
        logger.info("Deleted %d object(s) under prefix '%s'", len(items), prefix)
        return len(items)


def main() -> int:
    parser = argparse.ArgumentParser(description="Cloudflare R2 / S3 storage operations.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("test", help="Test R2/S3 bucket connectivity")

    p_up = sub.add_parser("upload", help="Upload a file to R2/S3")
    p_up.add_argument("local_path", type=Path)
    p_up.add_argument("remote_key", type=str)

    p_dn = sub.add_parser("download", help="Download a file from R2/S3")
    p_dn.add_argument("remote_key", type=str)
    p_dn.add_argument("local_path", type=Path)

    p_pre = sub.add_parser("presign", help="Generate temporary presigned download URL")
    p_pre.add_argument("remote_key", type=str)
    p_pre.add_argument("--ttl", type=int, default=3600)

    p_cln = sub.add_parser("cleanup", help="Delete all objects under a prefix")
    p_cln.add_argument("prefix", type=str)

    sub.add_parser("configure", help="Interactively configure R2/S3 endpoint, bucket, and keyring credentials")

    args = parser.parse_args()
    if args.cmd == "configure":
        cfg = load_editing_settings()
        cloud = cfg.setdefault("cloud", {})
        ep = input(f"R2/S3 Endpoint URL [{cloud.get('endpoint_url', '')}]: ").strip() or cloud.get("endpoint_url", "")
        bk = input(f"Bucket Name [{cloud.get('bucket_name', '')}]: ").strip() or cloud.get("bucket_name", "")
        rg = input(f"Region [{cloud.get('region', 'auto')}]: ").strip() or cloud.get("region", "auto")
        ak = getpass.getpass("Access Key ID (hidden, saved to Windows Credential Manager): ").strip()
        sk = getpass.getpass("Secret Access Key (hidden, saved to Windows Credential Manager): ").strip()
        cloud["endpoint_url"] = ep
        cloud["bucket_name"] = bk
        cloud["region"] = rg
        save_json(CONFIG_DIR / "editing_settings.json", cfg)
        if ak:
            set_secret("r2_access_key_id", ak)
        if sk:
            set_secret("r2_secret_access_key", sk)
        print("Saved cloud storage settings and keyring credentials.")
        return 0

    client = CloudStorageClient()

    if args.cmd == "test":
        print(client.test_connection())
    elif args.cmd == "upload":
        print(client.upload_file(args.local_path, args.remote_key))
    elif args.cmd == "download":
        print(client.download_file(args.remote_key, args.local_path))
    elif args.cmd == "presign":
        print(client.create_presigned_url(args.remote_key, args.ttl))
    elif args.cmd == "cleanup":
        print({"deleted": client.delete_prefix(args.prefix)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
