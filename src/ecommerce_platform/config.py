import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

VALID_ADDRESSING_STYLES = {"auto", "path", "virtual"}


def _get_optional(key: str) -> str | None:
    """Return None if the variable is unset or an empty string"""
    value = os.getenv(key, "").strip()
    return value or None


def _get_required(key: str) -> str:
    """Raise immediately on startup if a required variable is missing or blank."""
    value = _get_optional(key)
    if not value:
        raise ValueError(f"Missing required environment variable: {key}")
    return value


@dataclass(frozen=True)
class S3Config:
    region: str
    endpoint_url: str | None
    addressing_style: str | None
    bucket_bronze: str
    bucket_silver: str
    bucket_gold: str
    access_key_id: str | None = field(default=None, repr=False)
    secret_access_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls) -> "S3Config":
        access_key_id = _get_optional("AWS_ACCESS_KEY_ID")
        secret_access_key = _get_optional("AWS_SECRET_ACCESS_KEY")

        if bool(access_key_id) != bool(secret_access_key):
            raise ValueError(
                "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must either both set or both be omitted"
            )

        addressing_style = _get_optional("S3_ADDRESSING_STYLE")
        if addressing_style is not None:
            addressing_style = addressing_style.lower()
            if addressing_style not in VALID_ADDRESSING_STYLES:
                raise ValueError(
                    f"Invalid S3_ADDRESSING_STYLE '{addressing_style}'."
                    f"Must be one of: {', '.join(sorted(VALID_ADDRESSING_STYLES))}."
                )

        return cls(
            region=_get_optional("AWS_REGION") or "us-east-1",
            endpoint_url=_get_optional("S3_ENDPOINT_URL"),
            addressing_style=addressing_style,
            bucket_bronze=_get_required("S3_BUCKET_BRONZE"),
            bucket_silver=_get_required("S3_BUCKET_SILVER"),
            bucket_gold=_get_required("S3_BUCKET_GOLD"),
            access_key_id=access_key_id,
            secret_access_key=secret_access_key,
        )
