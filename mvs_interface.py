import struct
from pathlib import Path
import os
import numpy as np
from typing import Any, BinaryIO, Callable, Sequence


class SceneInterface:
    """Class for reading and writing interface mvs binary files"""

    MVSI_MAGIC = b"MVSI"
    MVS_MAGIC = b"MVS\x00"
    VERSION_MAX = 7
    DEFAULT_WRITE_VERSION = 7

    class _BW:
        """Binary writer for MVS files"""

        def __init__(self, fh: BinaryIO) -> None:
            self.fh = fh

        def write(self, data: bytes) -> None:
            self.fh.write(data)

        def u32(self, val: int) -> None:
            self.write(struct.pack("<I", val))

        def u64(self, val: int) -> None:
            self.write(struct.pack("<Q", val))

        def f32(self, val: float) -> None:
            self.write(struct.pack("<f", val))

        def f64(self, val: float) -> None:
            self.write(struct.pack("<d", val))

        def p3f(self, vals: Sequence[float]) -> None:
            self.write(struct.pack("<fff", *vals))

        def p3d(self, vals: Sequence[float]) -> None:
            self.write(struct.pack("<ddd", *vals))

        def mat33d(self, m: Sequence[Sequence[float]]) -> None:
            flat = list(m[0]) + list(m[1]) + list(m[2])
            self.write(struct.pack("<" + "d" * 9, *flat))

        def mat44d(self, m: Sequence[Sequence[float]]) -> None:
            flat = list(m[0]) + list(m[1]) + list(m[2]) + list(m[3])
            self.write(struct.pack("<" + "d" * 16, *flat))

        def col3(self, vals: Sequence[int]) -> None:
            self.write(struct.pack("<BBB", *vals))

        def string(self, s: str | os.PathLike[str] | bytes | None) -> None:
            if s is None:
                encoded = b""
            else:
                value = os.fspath(s)
                if isinstance(value, bytes):
                    encoded = value
                else:
                    encoded = value.encode("utf-8")
            self.u64(len(encoded))
            if len(encoded) > 0:
                self.write(encoded)

        def vec(self, items: Sequence[Any], write_fn: Callable[[Any], None]) -> None:
            self.u64(len(items))
            for item in items:
                write_fn(item)

    class _BR:
        def __init__(self, fh: BinaryIO) -> None:
            self.fh = fh
            cur = fh.tell()
            try:
                fh.seek(0, os.SEEK_END)
                self.size = fh.tell()
            finally:
                fh.seek(cur, os.SEEK_SET)

        def read(self, n: int) -> bytes:
            b = self.fh.read(n)
            if b is None or len(b) != n:
                raise EOFError("Unexpected EOF")
            return b

        def seek(self, off: int, whence: int = os.SEEK_SET) -> None:
            self.fh.seek(off, whence)

        def tell(self) -> int:
            return self.fh.tell()

        def u32(self) -> int:
            return int(struct.unpack("<I", self.read(4))[0])

        def u64(self) -> int:
            return int(struct.unpack("<Q", self.read(8))[0])

        def f32(self) -> float:
            return float(struct.unpack("<f", self.read(4))[0])

        def f64(self) -> float:
            return float(struct.unpack("<d", self.read(8))[0])

        def p3f(self) -> list[float]:
            return list(struct.unpack("<fff", self.read(12)))

        def p3d(self) -> list[float]:
            return list(struct.unpack("<ddd", self.read(24)))

        def mat33d(self) -> list[list[float]]:
            m = list(struct.unpack("<" + "d" * 9, self.read(8 * 9)))
            return [m[0:3], m[3:6], m[6:9]]

        def mat44d(self) -> list[list[float]]:
            m = list(struct.unpack("<" + "d" * 16, self.read(8 * 16)))
            return [m[0:4], m[4:8], m[8:12], m[12:16]]

        def col3(self) -> list[int]:
            return list(struct.unpack("<BBB", self.read(3)))

        def string(self) -> str:
            n = self.u64()
            if n == 0:
                return ""
            if n > 128 * 1024 * 1024 or n > (self.size - self.tell()):
                raise ValueError("Invalid string length")
            return self.read(n).decode("utf-8", errors="strict")

        def vec(self, fn: Callable[[], Any]) -> list[Any]:
            n = self.u64()
            return [fn() for _ in range(n)]

    @staticmethod
    def _detect_mvsi_version(br: "SceneInterface._BR") -> int:
        head = br.read(4)
        if head == SceneInterface.MVSI_MAGIC:
            ver = br.u32()
            _ = br.u32()
            if ver > SceneInterface.VERSION_MAX:
                raise ValueError("Unsupported MVSI version")
            return ver
        if head == SceneInterface.MVS_MAGIC:
            raise ValueError("MVS project file detected; use SaveInterface to export MVSI")
        br.seek(0)
        return 0

    @staticmethod
    def _read_optional_segments(
        br: "SceneInterface._BR", ver: int
    ) -> tuple[list[Any], list[Any], list[Any], list[list[float]], dict[str, Any]]:
        lines = []
        linesNormal = []
        linesColor = []
        transform = []
        obb = {}
        if ver > 0:

            def read_line() -> dict[str, Any]:
                pt1 = br.p3f()
                pt2 = br.p3f()

                def read_view() -> dict[str, Any]:
                    return {"imageID": br.u32(), "confidence": br.f32()}

                return {"pt1": pt1, "pt2": pt2, "views": br.vec(read_view)}

            lines = br.vec(read_line)
            linesNormal = br.vec(lambda: {"n": br.p3f()})
            linesColor = br.vec(lambda: {"c": br.col3()})
            if ver > 1:
                transform = br.mat44d()
                if ver > 5:
                    obb = {"rot": br.mat33d(), "ptMin": br.p3d(), "ptMax": br.p3d()}
        return lines, linesNormal, linesColor, transform, obb

    @staticmethod
    def read(path: Path) -> tuple[int, dict[str, Any]]:
        with open(str(path), "rb") as fh:
            br = SceneInterface._BR(fh)
            ver = SceneInterface._detect_mvsi_version(br)

            def read_platform() -> dict[str, Any]:
                name = br.string()

                def read_camera() -> dict[str, Any]:
                    cam = {
                        "name": br.string(),
                        "bandName": br.string() if ver > 3 else "",
                        "width": br.u32() if ver > 0 else 0,
                        "height": br.u32() if ver > 0 else 0,
                    }
                    cam["K"] = br.mat33d()
                    cam["R"] = br.mat33d()
                    cam["C"] = br.p3d()
                    return cam

                def read_pose() -> dict[str, Any]:
                    return {"R": br.mat33d(), "C": br.p3d()}

                return {
                    "name": name,
                    "cameras": br.vec(read_camera),
                    "poses": br.vec(read_pose),
                }

            def read_image() -> dict[str, Any]:
                d = {
                    "name": br.string(),
                    "maskName": br.string() if ver > 4 else "",
                    "platformID": br.u32(),
                    "cameraID": br.u32(),
                    "poseID": br.u32(),
                    "ID": br.u32() if ver > 2 else 0xFFFFFFFF,
                }
                if ver > 6:
                    d["minDepth"] = br.f32()
                    d["avgDepth"] = br.f32()
                    d["maxDepth"] = br.f32()

                    def read_vs() -> dict[str, Any]:
                        return {
                            "ID": br.u32(),
                            "points": br.u32(),
                            "scale": br.f32(),
                            "angle": br.f32(),
                            "area": br.f32(),
                            "score": br.f32(),
                        }

                    d["viewScores"] = br.vec(read_vs)
                else:
                    d["viewScores"] = []
                return d

            def read_vertex() -> dict[str, Any]:
                X = br.p3f()

                def read_view() -> dict[str, Any]:
                    return {"imageID": br.u32(), "confidence": br.f32()}

                return {"X": X, "views": br.vec(read_view)}

            platforms = br.vec(read_platform)
            images = br.vec(read_image)
            vertices = br.vec(read_vertex)
            verticesNormal = br.vec(lambda: {"n": br.p3f()})
            verticesColor = br.vec(lambda: {"c": br.col3()})
            lines, linesNormal, linesColor, transform, obb = SceneInterface._read_optional_segments(br, ver)

            iface = {
                "platforms": platforms,
                "images": images,
                "vertices": vertices,
                "verticesNormal": verticesNormal,
                "verticesColor": verticesColor,
                "lines": lines,
                "linesNormal": linesNormal,
                "linesColor": linesColor,
                "transform": transform,
                "obb": obb,
            }
            return ver, iface

    @staticmethod
    def _write_header(bw: "_BW", version: int) -> None:
        """Write MVS file header."""
        bw.write(SceneInterface.MVSI_MAGIC)
        bw.u32(version)
        bw.u32(0)  # reserved

    @staticmethod
    def _write_platforms(bw: "_BW", platforms: list[dict[str, Any]], version: int) -> None:
        """Write platforms section (cameras and poses)."""

        def write_camera(cam: dict[str, Any]) -> None:
            bw.string(cam.get("name", ""))
            if version > 3:
                bw.string(cam.get("bandName", ""))
            if version > 0:
                bw.u32(cam.get("width", 0))
                bw.u32(cam.get("height", 0))
            bw.mat33d(cam["K"])
            bw.mat33d(cam.get("R", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
            bw.p3d(cam.get("C", [0.0, 0.0, 0.0]))

        def write_pose(pose: dict[str, Any]) -> None:
            bw.mat33d(pose["R"])
            bw.p3d(pose["C"])

        def write_platform(plat: dict[str, Any]) -> None:
            bw.string(plat.get("name", ""))
            bw.vec(plat.get("cameras", []), write_camera)
            bw.vec(plat.get("poses", []), write_pose)

        bw.vec(platforms, write_platform)

    @staticmethod
    def _write_images(bw: "_BW", images: list[dict[str, Any]], version: int) -> None:
        """Write images section."""

        def write_view_score(vs: dict[str, Any]) -> None:
            bw.u32(vs.get("ID", 0))
            bw.u32(vs.get("points", 0))
            bw.f32(vs.get("scale", 0.0))
            bw.f32(vs.get("angle", 0.0))
            bw.f32(vs.get("area", 0.0))
            bw.f32(vs.get("score", 0.0))

        def write_image(img: dict[str, Any]) -> None:
            bw.string(img.get("name", ""))
            if version > 4:
                bw.string(img.get("maskName", ""))
            bw.u32(img.get("platformID", 0))
            bw.u32(img.get("cameraID", 0))
            bw.u32(img.get("poseID", 0))
            if version > 2:
                bw.u32(img.get("ID", 0xFFFFFFFF))
            if version > 6:
                bw.f32(img.get("minDepth", 0.0))
                bw.f32(img.get("avgDepth", 0.0))
                bw.f32(img.get("maxDepth", 0.0))
                bw.vec(img.get("viewScores", []), write_view_score)

        bw.vec(images, write_image)

    @staticmethod
    def _write_vertices(
        bw: "_BW",
        vertices: list[dict[str, Any]] | None = None,
        *,
        vertices_xyz: np.ndarray | None = None,
        vertices_views: list[list[dict[str, Any]]] | None = None,
        views_image_ids: np.ndarray | None = None,
        views_offsets: np.ndarray | None = None,
    ) -> None:
        """Write vertices section with views.

        Accepts vertex data in three formats (checked in order):

        1. **CSR numpy** (most compact): ``vertices_xyz`` + ``views_image_ids``
           + ``views_offsets``.  ``views_offsets`` has length N+1; vertex *i*
           owns image-IDs ``views_image_ids[offsets[i]:offsets[i+1]]``.
           Confidence is written as 1.0 for every view.
        2. **Numpy + list-of-lists**: ``vertices_xyz`` + ``vertices_views``
           (list of list-of-dicts with ``imageID`` / ``confidence``).
        3. **Legacy dicts**: ``vertices`` (list of dicts with ``X`` / ``views``).
        """

        def write_view(view: dict[str, Any]) -> None:
            bw.u32(view["imageID"])
            bw.f32(view.get("confidence", 1.0))

        if vertices_xyz is not None and views_image_ids is not None and views_offsets is not None:
            # CSR compact path – no Python dicts at all
            n = len(vertices_xyz)
            bw.u64(n)
            _pack_u32 = struct.Struct("<I").pack
            _pack_f32 = struct.Struct("<f").pack
            _conf_bytes = _pack_f32(1.0)
            for i in range(n):
                bw.p3f(vertices_xyz[i])
                start = int(views_offsets[i])
                end = int(views_offsets[i + 1])
                bw.u64(end - start)
                for j in range(start, end):
                    bw.write(_pack_u32(int(views_image_ids[j])))
                    bw.write(_conf_bytes)
        elif vertices_xyz is not None:
            n = len(vertices_xyz)
            views = vertices_views or [[] for _ in range(n)]
            bw.u64(n)
            for i in range(n):
                bw.p3f(vertices_xyz[i])
                bw.vec(views[i], write_view)
        elif vertices is not None:

            def write_vertex(vert: dict[str, Any]) -> None:
                bw.p3f(vert["X"])
                bw.vec(vert.get("views", []), write_view)

            bw.vec(vertices, write_vertex)
        else:
            bw.u64(0)

    @staticmethod
    def _write_vertex_attributes(
        bw: "_BW",
        normals: list[dict[str, Any]] | None = None,
        colors: list[dict[str, Any]] | None = None,
        *,
        normals_array: np.ndarray | None = None,
        colors_array: np.ndarray | None = None,
    ) -> None:
        """Write vertex normals and colors.

        Accepts either the legacy list-of-dicts or compact numpy arrays.
        """
        # -- normals --
        if normals_array is not None:
            n = len(normals_array)
            bw.u64(n)
            for i in range(n):
                bw.p3f(normals_array[i])
        elif normals is not None:

            def write_normal(vn: dict[str, Any]) -> None:
                bw.p3f(vn.get("n", [0.0, 0.0, 1.0]))

            bw.vec(normals, write_normal)
        else:
            bw.u64(0)

        # -- colors --
        if colors_array is not None:
            n = len(colors_array)
            bw.u64(n)
            for i in range(n):
                bw.col3(colors_array[i])
        elif colors is not None:

            def write_color(vc: dict[str, Any]) -> None:
                bw.col3(vc.get("c", [128, 128, 128]))

            bw.vec(colors, write_color)
        else:
            bw.u64(0)

    @staticmethod
    def _write_lines(
        bw: "_BW",
        lines: list[dict[str, Any]],
        normals: list[dict[str, Any]],
        colors: list[dict[str, Any]],
    ) -> None:
        """Write lines section with normals and colors."""

        def write_line_view(view: dict[str, Any]) -> None:
            bw.u32(view["imageID"])
            bw.f32(view.get("confidence", 1.0))

        def write_line(line: dict[str, Any]) -> None:
            bw.p3f(line["pt1"])
            bw.p3f(line["pt2"])
            bw.vec(line.get("views", []), write_line_view)

        def write_normal(ln: dict[str, Any]) -> None:
            bw.p3f(ln.get("n", [0.0, 0.0, 1.0]))

        def write_color(lc: dict[str, Any]) -> None:
            bw.col3(lc.get("c", [128, 128, 128]))

        bw.vec(lines, write_line)
        bw.vec(normals, write_normal)
        bw.vec(colors, write_color)

    @staticmethod
    def _write_transform(bw: "_BW", transform: list[list[float]]) -> None:
        """Write transform matrix."""
        if transform:
            bw.mat44d(transform)
        else:
            # Identity transform
            bw.mat44d(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )

    @staticmethod
    def _write_obb(bw: "_BW", obb: dict[str, Any]) -> None:
        """Write oriented bounding box."""
        if obb:
            bw.mat33d(obb["rot"])
            bw.p3d(obb["ptMin"])
            bw.p3d(obb["ptMax"])
        else:
            # Default OBB
            bw.mat33d([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            bw.p3d([0.0, 0.0, 0.0])
            bw.p3d([0.0, 0.0, 0.0])

    @staticmethod
    def export_points_colors_normals(scene_data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Export points and colors from scene data.

        Handles both compact numpy format (``vertices_xyz``, ``normals_array``,
        ``colors_array``) and legacy list-of-dicts format.
        """
        # Compact numpy path
        if "vertices_xyz" in scene_data:
            points = scene_data["vertices_xyz"]
        else:
            vertices = scene_data.get("vertices", [])
            points = np.array([vertex["X"] for vertex in vertices])

        if "colors_array" in scene_data:
            colors = scene_data["colors_array"]
        else:
            vertex_colors = scene_data.get("verticesColor", [])
            colors = np.array([color["c"] for color in vertex_colors])

        if "normals_array" in scene_data:
            normals = scene_data["normals_array"]
        else:
            vertices_normal = scene_data.get("verticesNormal", [])
            normals = np.array([normal["n"] for normal in vertices_normal])

        return points, colors, normals

    @staticmethod
    def save(path: Path, scene_data: dict[str, Any], version: int | None = None) -> None:
        """
        Save scene data to an MVS interface file.

        Args:
            path: Output file path
            scene_data: Dictionary containing scene data.  Vertex data may be
                provided in *either* the legacy dict-per-vertex format or the
                compact numpy format (preferred for large scenes):

                Legacy format:
                    - vertices: list of {X, views[]}
                    - verticesNormal: list of {n}
                    - verticesColor: list of {c} (BGR)

                Compact format:
                    - vertices_xyz: np.ndarray (N, 3) float32  – positions
                    - normals_array: np.ndarray (N, 3) float32 – normals
                    - colors_array: np.ndarray (N, 3) uint8    – colors (BGR)

                    View information (choose one representation):
                        - vertices_views: list[list[dict]]
                          Per-vertex list of view dicts, matching the legacy
                          ``vertices[*]["views"]`` structure.

                        - views_image_ids: np.ndarray (M,) int32
                          Concatenated image/view IDs for all vertices in a
                          single 1D array (CSR-style).

                        - views_offsets: np.ndarray (N + 1,) int64 or int32
                          Offsets into ``views_image_ids`` such that the views
                          for vertex i are in
                          ``views_image_ids[views_offsets[i]:views_offsets[i+1]]``.

                    The CSR-style representation (``views_image_ids`` +
                    ``views_offsets``) is the most memory-efficient path and is
                    what ``fuse_depthmaps.export_scene_data()`` produces.
                Other keys (always required):
                - platforms, images, lines, linesNormal, linesColor,
                  transform, obb
            version: MVS version to write (default: DEFAULT_WRITE_VERSION)
        """
        if version is None:
            version = SceneInterface.DEFAULT_WRITE_VERSION

        with open(str(path), "wb") as fh:
            bw = SceneInterface._BW(fh)

            # Write header
            SceneInterface._write_header(bw, version)

            # Write main sections
            SceneInterface._write_platforms(bw, scene_data.get("platforms", []), version)
            SceneInterface._write_images(bw, scene_data.get("images", []), version)
            SceneInterface._write_vertices(
                bw,
                vertices=scene_data.get("vertices"),
                vertices_xyz=scene_data.get("vertices_xyz"),
                vertices_views=scene_data.get("vertices_views"),
                views_image_ids=scene_data.get("views_image_ids"),
                views_offsets=scene_data.get("views_offsets"),
            )
            SceneInterface._write_vertex_attributes(
                bw,
                normals=scene_data.get("verticesNormal"),
                colors=scene_data.get("verticesColor"),
                normals_array=scene_data.get("normals_array"),
                colors_array=scene_data.get("colors_array"),
            )

            # Write optional segments (version > 0)
            if version > 0:
                SceneInterface._write_lines(
                    bw,
                    scene_data.get("lines", []),
                    scene_data.get("linesNormal", []),
                    scene_data.get("linesColor", []),
                )

                # Write transform (version > 1)
                if version > 1:
                    SceneInterface._write_transform(bw, scene_data.get("transform", []))

                    # Write OBB (version > 5)
                    if version > 5:
                        SceneInterface._write_obb(bw, scene_data.get("obb", {}))
