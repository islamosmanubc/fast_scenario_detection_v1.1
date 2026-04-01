"""MP4 SEI extractor (Tesla-style SEI user data with protobuf payload)."""

from __future__ import annotations

import importlib
import os
import struct
from pathlib import Path
from typing import Any, BinaryIO, Generator, Optional, Tuple

# Must be set before importing protobuf modules in environments where C++ runtime
# mismatches generated code.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from google.protobuf.json_format import MessageToDict
from google.protobuf.message import DecodeError


def _load_dashcam_pb2(dashcam_pb2_module: Any | None = None) -> Any:
    """Resolve a module that provides SeiMetadata protobuf."""
    if dashcam_pb2_module is not None:
        return dashcam_pb2_module

    candidates = (
        "sei_runtime.dashcam_pb2",
        "dashcam_pb2",
        "global_occupancy_grid.sei_data.src.dashcam_pb2",
    )
    for mod in candidates:
        try:
            return importlib.import_module(mod)
        except ImportError:
            continue
    raise ImportError(
        "Could not import dashcam_pb2. Provide dashcam_pb2_module explicitly or "
        "generate/install dashcam_pb2 in your app."
    )


def find_mdat(fp: BinaryIO) -> Tuple[int, int]:
    """Return (offset, size) for first MP4 mdat atom payload."""
    fp.seek(0)
    while True:
        header = fp.read(8)
        if len(header) < 8:
            raise RuntimeError("mdat atom not found")
        size32, atom_type = struct.unpack(">I4s", header)
        if size32 == 1:
            ext = fp.read(8)
            if len(ext) != 8:
                raise RuntimeError("truncated extended atom size")
            atom_size = struct.unpack(">Q", ext)[0]
            header_size = 16
        else:
            atom_size = size32 if size32 else 0
            header_size = 8

        if atom_type == b"mdat":
            payload_size = atom_size - header_size if atom_size else 0
            return fp.tell(), payload_size

        if atom_size < header_size:
            raise RuntimeError("invalid MP4 atom size")
        fp.seek(atom_size - header_size, 1)


def iter_nals(fp: BinaryIO, offset: int, size: int) -> Generator[bytes, None, None]:
    """Yield SEI user-data-unregistered NAL units from mdat payload."""
    nal_id_sei = 6
    nal_sei_user_data_unregistered = 5

    fp.seek(offset)
    consumed = 0
    while size == 0 or consumed < size:
        header = fp.read(4)
        if len(header) < 4:
            break
        nal_size = struct.unpack(">I", header)[0]
        if nal_size < 2:
            fp.seek(nal_size, 1)
            consumed += 4 + nal_size
            continue

        first_two = fp.read(2)
        if len(first_two) != 2:
            break

        if (first_two[0] & 0x1F) != nal_id_sei or first_two[1] != nal_sei_user_data_unregistered:
            fp.seek(nal_size - 2, 1)
            consumed += 4 + nal_size
            continue

        rest = fp.read(nal_size - 2)
        if len(rest) != nal_size - 2:
            break
        consumed += 4 + nal_size
        yield first_two + rest


def strip_emulation_prevention_bytes(data: bytes) -> bytes:
    """Remove 0x03 emulation-prevention bytes that follow 0x00 0x00."""
    out = bytearray()
    zero_count = 0
    for b in data:
        if zero_count >= 2 and b == 0x03:
            zero_count = 0
            continue
        out.append(b)
        zero_count = 0 if b != 0 else zero_count + 1
    return bytes(out)


def extract_proto_payload(nal: bytes) -> Optional[bytes]:
    """
    Extract protobuf payload from a matched SEI NAL.

    This follows the same parsing behavior as the existing extractor used in this repo.
    """
    if not isinstance(nal, bytes) or len(nal) < 2:
        return None
    for i in range(3, len(nal) - 1):
        b = nal[i]
        if b == 0x42:
            continue
        if b == 0x69:
            if i > 2:
                return strip_emulation_prevention_bytes(nal[i + 1 : -1])
            break
        break
    return None


def iter_sei_messages(
    fp: BinaryIO,
    offset: int,
    size: int,
    dashcam_pb2_module: Any | None = None,
) -> Generator[Any, None, None]:
    """Yield parsed SeiMetadata protobuf messages."""
    dashcam_pb2 = _load_dashcam_pb2(dashcam_pb2_module)
    for nal in iter_nals(fp, offset, size):
        payload = extract_proto_payload(nal)
        if not payload:
            continue
        meta = dashcam_pb2.SeiMetadata()
        try:
            meta.ParseFromString(payload)
        except DecodeError:
            continue
        yield meta


def extract_sei_from_video(
    video_path: str | Path,
    dashcam_pb2_module: Any | None = None,
) -> list[dict[str, Any]]:
    """Extract per-frame SEI metadata dictionaries from an MP4 file."""
    video_path = Path(video_path)
    rows: list[dict[str, Any]] = []
    with video_path.open("rb") as fp:
        offset, size = find_mdat(fp)
        for meta in iter_sei_messages(fp, offset, size, dashcam_pb2_module):
            rows.append(MessageToDict(meta, preserving_proto_field_name=True))
    return rows


def check_video_has_sei(
    video_path: str | Path,
    dashcam_pb2_module: Any | None = None,
) -> bool:
    """Quickly check whether an MP4 has at least one decodable SEI message."""
    video_path = Path(video_path)
    try:
        with video_path.open("rb") as fp:
            offset, size = find_mdat(fp)
            for _ in iter_sei_messages(fp, offset, size, dashcam_pb2_module):
                return True
    except Exception:
        return False
    return False

