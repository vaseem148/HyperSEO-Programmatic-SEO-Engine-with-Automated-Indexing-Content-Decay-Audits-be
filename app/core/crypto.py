"""Encryption for stored secrets (Fernet: AES-128-CBC + HMAC-SHA256, from `cryptography`).

The key comes from SECRETS_KEY and never touches the database. Ciphertext is stored as bytes;
plaintext only exists in memory while a provider uses it, and is never returned by the API.
"""

import hashlib

from cryptography.fernet import Fernet, InvalidToken

from app.core.errors import AppError


class SecretBox:
    def __init__(self, key: str) -> None:
        self._fernet = Fernet(key.encode())

    def encrypt(self, plaintext: str) -> bytes:
        return self._fernet.encrypt(plaintext.encode())

    def decrypt(self, ciphertext: bytes) -> str:
        try:
            return self._fernet.decrypt(ciphertext).decode()
        except InvalidToken as exc:
            raise AppError(
                "SECRET_UNREADABLE", "Stored secret cannot be decrypted (key rotated?)", 500
            ) from exc


def fingerprint(plaintext: str) -> str:
    """A short, non-reversible identifier to show which secret is stored."""
    return hashlib.sha256(plaintext.encode()).hexdigest()[:12]
