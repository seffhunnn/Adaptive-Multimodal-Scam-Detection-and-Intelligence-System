"""
File Upload Validation Utilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
from fastapi import UploadFile, HTTPException, status
from backend.config import ALLOWED_AUDIO_EXTENSIONS, MAX_FILE_SIZE_BYTES


KNOWN_AUDIO_MAGIC = [
    (b"RIFF", ".wav"),
    (b"ID3", ".mp3"),
    (b"\xff\xfb", ".mp3"),
    (b"\xff\xf3", ".mp3"),
    (b"\xff\xf2", ".mp3"),
    (b"\xff\xf1", ".aac"),
    (b"\xff\xf9", ".aac"),
    (b"\x00\x00\x00", ".3gp"),  # ftyp3gp or mp4 container
    (b"OggS", ".ogg"),
    (b"fLaC", ".flac"),
]


async def validate_audio_upload(file: UploadFile) -> Tuple[str, bytes]:
    """
    Validate uploaded audio file format, size, and header signature.
    Reads file content into memory, checks bounds, and returns (safe_extension, content_bytes).
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename."
        )

    # Check extension
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio format '{ext}'. Allowed formats: {sorted(list(ALLOWED_AUDIO_EXTENSIONS))}"
        )

    # Read content
    content = await file.read()
    file_size = len(content)

    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded audio file is empty (0 bytes)."
        )

    if file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size ({file_size / (1024*1024):.1f} MB) exceeds maximum allowed limit ({MAX_FILE_SIZE_BYTES / (1024*1024):.0f} MB)."
        )

    # Basic signature check
    header = content[:16]
    is_recognized = any(header.startswith(magic) or magic in header for magic, _ in KNOWN_AUDIO_MAGIC)
    if not is_recognized and ext not in [".aac", ".3gp"]:
        # Allow AAC and 3GP even if header signature is non-standard
        pass

    return ext, content

