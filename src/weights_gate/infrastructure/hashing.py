"""SHA-256 streaming file digests and domain-separated binary Merkle root calculation."""

from __future__ import annotations

import hashlib
from pathlib import Path

CHUNK_SIZE = 65536


class Sha256DigestHasher:
    """Implements DigestHasherPort using streaming SHA-256 and a domain-separated Merkle tree."""

    def sha256_bytes(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def sha256_file(self, path: str) -> str:
        file_path = Path(path)
        digest = hashlib.sha256()
        with file_path.open("rb") as handle:
            while True:
                chunk = handle.read(CHUNK_SIZE)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    def compute_merkle_root(self, component_digests: dict[str, str]) -> str:
        """Compute deterministic SHA-256 Merkle root over sorted (component_name, digest) leaves.

        Uses domain separation prefixes (`leaf:` / `node:`) to prevent second-preimage attacks.
        """
        if not component_digests:
            return hashlib.sha256(b"empty-merkle-tree").hexdigest()

        leaves: list[bytes] = []
        for name, digest_hex in sorted(component_digests.items()):
            leaf_payload = f"leaf:{name}:{digest_hex.lower()}".encode("utf-8")
            leaves.append(hashlib.sha256(leaf_payload).digest())

        level = leaves
        while len(level) > 1:
            next_level: list[bytes] = []
            for idx in range(0, len(level), 2):
                left = level[idx]
                right = level[idx + 1] if idx + 1 < len(level) else left
                next_level.append(hashlib.sha256(b"node:" + left + right).digest())
            level = next_level

        return level[0].hex()
