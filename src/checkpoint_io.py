"""
Reusable checkpoint restoration utilities.

Project:
    RP_V_Curvature_Interventions

Initial application:
    Experiment 3, Stage E3.4.

The module preserves the validated schema-aware
deserialization functions from Experiment 3.

The checkpoint is treated as read-only.

Supported serialization methods:
    - native_parquet
    - typed_json_object_columns_v1
"""

from pathlib import Path

import hashlib
import json

import numpy as np
import pandas as pd


__version__ = "1.0.0"



def e29_decode_scalar(encoded):

    record = json.loads(encoded)

    value_type = record["type"]
    value = record["value"]

    if value_type == "none":
        return None

    if value_type == "pd_na":
        return pd.NA

    if value_type == "pd_nat":
        return pd.NaT

    if value_type == "bool":
        return bool(value)

    if value_type == "int":
        return int(value)

    if value_type == "float":
        return float.fromhex(value)

    if value_type == "str":
        return value

    if value_type == "tuple":
        return tuple(
            e29_decode_scalar(item)
            for item in value
        )

    if value_type == "numpy_scalar":
        return np.dtype(record["dtype"]).type(
            e29_decode_scalar(value)
        )

    raise ValueError(
        f"Unknown encoded scalar type: {value_type}"
    )


def e29_restore_range_index(index, specification):

    if specification is None:
        return index

    assert specification["index_type"] == "RangeIndex"

    restored_index = pd.RangeIndex(
        start=specification["start"],
        stop=specification["stop"],
        step=specification["step"],
        name=e29_decode_scalar(specification["name"]),
    )

    # Verify values before restoring the original index class.
    # This prevents index reconstruction from hiding data errors.

    assert len(index) == len(restored_index)

    assert np.array_equal(
        index.to_numpy(),
        restored_index.to_numpy(),
    )

    assert index.name == restored_index.name

    return restored_index


def e29_decode_dataframe(encoded, schema):

    restored = encoded.copy(deep=True)

    # Restore heterogeneous object columns.

    for specification in schema.get(
        "encoded_columns", []
    ):

        position = specification["position"]

        series = restored.iloc[:, position]

        decoded_series = pd.Series(
            [
                e29_decode_scalar(value)
                for value in series
            ],
            index=series.index,
            dtype=object,
        )

        restored.isetitem(
            position,
            decoded_series,
        )

    # Restore the original RangeIndex where necessary.

    restored.index = e29_restore_range_index(
        restored.index,
        schema.get("range_index"),
    )

    # Restore RangeIndex column labels where applicable.
    # MultiIndex columns are preserved without modification.

    restored.columns = e29_restore_range_index(
        restored.columns,
        schema.get("range_columns"),
    )

    return restored


def e29_load_checkpoint_dataset(path, schema):

    frame = pd.read_parquet(

        path,

        engine="pyarrow",

    )

    encoding = schema["encoding"]

    if encoding == "native_parquet":

        return frame

    if encoding == "typed_json_object_columns_v1":

        return e29_decode_dataframe(frame, schema)

    raise ValueError(

        f"Unsupported serialization encoding: {encoding}"

    )


def e29_assert_exact_roundtrip(original, restored):

    pd.testing.assert_frame_equal(

        original,
        restored,

        check_dtype=True,
        check_exact=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
        check_like=False,
        check_categorical=True,
        check_freq=True,
        check_flags=True,

    )

    assert original.attrs == restored.attrs

    return True




def sha256_file(path, chunk_size=1024 * 1024):
    """Calculate the SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(chunk_size),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


class Checkpoint:
    """Read-only interface for a sealed analytical checkpoint."""

    def __init__(
        self,
        checkpoint_dir,
        manifest_name="E3_stage4_manifest.json",
        expected_manifest_sha256=None,
        verify=True,
    ):

        self.root = Path(
            checkpoint_dir
        ).resolve()

        if not self.root.is_dir():
            raise FileNotFoundError(self.root)

        self.manifest_path = self._safe_path(
            manifest_name
        )

        self.checksum_path = self._safe_path(
            manifest_name + ".sha256"
        )

        self.manifest_sha256 = sha256_file(
            self.manifest_path
        )

        if expected_manifest_sha256 is not None:

            if (
                self.manifest_sha256
                != expected_manifest_sha256.lower()
            ):
                raise ValueError(
                    "Trusted manifest checksum mismatch."
                )

        checksum_parts = (
            self.checksum_path
            .read_text(encoding="utf-8")
            .strip()
            .split(maxsplit=1)
        )

        if len(checksum_parts) != 2:
            raise ValueError(
                "Invalid manifest checksum sidecar."
            )

        if (
            checksum_parts[0].lower()
            != self.manifest_sha256
        ):
            raise ValueError(
                "Manifest checksum mismatch."
            )

        if (
            checksum_parts[1].strip().lstrip("*")
            != self.manifest_path.name
        ):
            raise ValueError(
                "Manifest checksum filename mismatch."
            )

        with self.manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            self.manifest = json.load(file)

        self.file_registry = (
            self.manifest["registered_files"]
        )

        if not isinstance(
            self.file_registry,
            dict,
        ):
            raise TypeError(
                "Unsupported file registry structure."
            )

        self.integrity_verified = False

        if verify:
            self.verify_integrity()

        schema_relative_path = (
            self.manifest["serialization_schema_path"]
        )

        self._verify_registered_file(
            schema_relative_path
        )

        schema_path = self._safe_path(
            schema_relative_path
        )

        with schema_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            self.serialization_document = json.load(
                file
            )

        self.schemas = (
            self.serialization_document["datasets"]
        )

        self.dataset_registry = {}

        for relative_path in self.file_registry:

            if not relative_path.endswith(".parquet"):
                continue

            dataset_id = Path(
                relative_path
            ).stem

            if dataset_id in self.dataset_registry:
                raise ValueError(
                    f"Duplicate dataset ID: {dataset_id}"
                )

            self.dataset_registry[
                dataset_id
            ] = relative_path

        if (
            set(self.dataset_registry)
            != set(self.schemas)
        ):
            raise ValueError(
                "Dataset and serialization schema "
                "registries do not reconcile."
            )

        self._alias_registry = None


    def _safe_path(self, relative_path):
        """Resolve a path within the checkpoint directory."""

        relative = Path(relative_path)

        if relative.is_absolute():
            raise ValueError(
                f"Absolute checkpoint path: {relative}"
            )

        resolved = (
            self.root / relative
        ).resolve()

        if not resolved.is_relative_to(self.root):
            raise ValueError(
                f"Unsafe checkpoint path: {relative}"
            )

        return resolved


    def _verify_registered_file(self, relative_path):
        """Verify a registered file against the manifest."""

        if relative_path not in self.file_registry:
            raise KeyError(
                f"Unregistered file: {relative_path}"
            )

        path = self._safe_path(relative_path)

        record = self.file_registry[
            relative_path
        ]

        if not path.is_file():
            raise FileNotFoundError(path)

        if (
            path.stat().st_size
            != int(record["size_bytes"])
        ):
            raise ValueError(
                f"File-size mismatch: {relative_path}"
            )

        if (
            sha256_file(path)
            != record["sha256"].lower()
        ):
            raise ValueError(
                f"Checksum mismatch: {relative_path}"
            )

        return path


    def verify_integrity(self):
        """Verify all files and the physical checkpoint inventory."""

        self.integrity_verified = False

        if (
            sha256_file(self.manifest_path)
            != self.manifest_sha256
        ):
            raise ValueError(
                "Manifest changed after checkpoint opening."
            )

        checksum_parts = (
            self.checksum_path
            .read_text(encoding="utf-8")
            .strip()
            .split(maxsplit=1)
        )

        if (
            len(checksum_parts) != 2
            or checksum_parts[0].lower()
                != self.manifest_sha256
            or checksum_parts[1].strip().lstrip("*")
                != self.manifest_path.name
        ):
            raise ValueError(
                "Invalid detached manifest checksum."
            )

        records = []

        for relative_path in sorted(
            self.file_registry
        ):

            path = self._verify_registered_file(
                relative_path
            )

            records.append({

                "relative_path": relative_path,

                "size_bytes": path.stat().st_size,

                "checksum_valid": True,

                "size_valid": True,

                "passed": True,
            })

        expected_paths = set(
            self.file_registry
        ) | {

            self.manifest_path.relative_to(
                self.root
            ).as_posix(),

            self.checksum_path.relative_to(
                self.root
            ).as_posix(),
        }

        actual_paths = {

            path.relative_to(
                self.root
            ).as_posix()

            for path in self.root.rglob("*")

            if path.is_file()
        }

        missing = expected_paths - actual_paths

        unexpected = actual_paths - expected_paths

        if missing or unexpected:

            raise ValueError(
                "Checkpoint inventory mismatch. "
                f"Missing: {sorted(missing)}; "
                f"Unexpected: {sorted(unexpected)}"
            )

        self.integrity_verified = True

        return pd.DataFrame(records)


    def list_datasets(self):
        """List all authoritative datasets."""

        return pd.DataFrame([

            {
                "dataset_id": dataset_id,

                "relative_path": relative_path,

                "encoding": self.schemas[
                    dataset_id
                ]["encoding"],
            }

            for dataset_id, relative_path
            in sorted(
                self.dataset_registry.items()
            )
        ])


    def load_dataset(
        self,
        dataset_id,
        verify=True,
    ):
        """Restore one authoritative dataset."""

        if dataset_id not in self.dataset_registry:

            raise KeyError(
                f"Unknown dataset ID: {dataset_id}"
            )

        relative_path = self.dataset_registry[
            dataset_id
        ]

        if verify:

            path = self._verify_registered_file(
                relative_path
            )

        else:

            path = self._safe_path(
                relative_path
            )

        return e29_load_checkpoint_dataset(

            path,

            self.schemas[dataset_id],
        )


    def load_all_datasets(self, verify=True):
        """Restore every authoritative analytical dataset."""

        return {

            dataset_id: self.load_dataset(
                dataset_id,
                verify=verify,
            )

            for dataset_id
            in sorted(self.dataset_registry)
        }


    def resolve_dataset_id(self, dataset_id):
        """Resolve an original dataset ID to its canonical ID."""

        if dataset_id in self.dataset_registry:
            return dataset_id

        if self._alias_registry is None:

            alias_frame = self.load_dataset(
                "checkpoint_metadata__dataset_alias_registry"
            )

            if not alias_frame["dataset_id"].is_unique:

                raise ValueError(
                    "Duplicate original dataset identities."
                )

            self._alias_registry = dict(zip(

                alias_frame["dataset_id"],

                alias_frame["canonical_dataset_id"],
            ))

        if dataset_id not in self._alias_registry:

            raise KeyError(
                f"Unknown original dataset ID: {dataset_id}"
            )

        canonical_id = self._alias_registry[
            dataset_id
        ]

        if canonical_id not in self.dataset_registry:

            raise ValueError(
                f"Unresolvable canonical ID: {canonical_id}"
            )

        return canonical_id


    def load_original_dataset(
        self,
        dataset_id,
        verify=True,
    ):
        """Restore an original dataset using its identity."""

        canonical_id = self.resolve_dataset_id(
            dataset_id
        )

        return self.load_dataset(
            canonical_id,
            verify=verify,
        )


    def list_figures(self):
        """List registered publication figure files."""

        return pd.DataFrame([

            {
                "relative_path": relative_path,

                "format": Path(
                    relative_path
                ).suffix.lstrip("."),

                "size_bytes": record["size_bytes"],

                "sha256": record["sha256"],
            }

            for relative_path, record
            in sorted(self.file_registry.items())

            if relative_path.startswith("figures/")

            and Path(relative_path).suffix.lower()
            in {".pdf", ".png", ".svg"}
        ])


def load_checkpoint(
    checkpoint_dir,
    manifest_name="E3_stage4_manifest.json",
    expected_manifest_sha256=None,
    verify=True,
):
    """Open a read-only analytical checkpoint."""

    return Checkpoint(

        checkpoint_dir=checkpoint_dir,

        manifest_name=manifest_name,

        expected_manifest_sha256=(
            expected_manifest_sha256
        ),

        verify=verify,
    )


