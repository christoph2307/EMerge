# EMerge is an open source Python based FEM EM simulation module.
# Copyright (C) 2025  Robert Fennis.

# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 2
# of the License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program; if not, see
# <https://www.gnu.org/licenses/>.

# Last Cleanup: 2025-01-01
import gmsh  # type: ignore
from .geometry import GeoVolume, GeoObject, GeoSurface
from .selection import Selection, FaceSelection
from .periodic import PeriodicCell
import numpy as np
from typing import Iterable, Callable, Any, TypeVar
from loguru import logger
from enum import Enum
from .bc import Periodic, BoundaryCondition



# [Written by Claude]
def _curve_sampling(curve_tags: list[int], size: float) -> int:
    """The number of sample points per curve for a gmsh Distance field.

    The Distance field measures the distance to points sampled on each curve, not to the curve itself.
    With a fixed number of samples, long curves get sample points far apart and the mesh size pulsates
    between them. Sample at least twice per mesh size (the same count is used for every curve in the field).

    Args:
        curve_tags (list[int]): The curves of the Distance field
        size (float): The target mesh size near the curves (modelling units)

    Returns:
        int: The number of sample points per curve (at least 100)
    """
    length = max((gmsh.model.occ.getMass(1, tag) for tag in curve_tags), default=0.0)
    return max(100, int(np.ceil(2 * length / size)) + 1)

# [Written by Claude]
def _growth_distance(size: float, max_size: float, growth_rate: float = 3.0) -> float:
    """The distance over which a Threshold field grows from size to max_size, as in Mesher.set_boundary_size."""
    return max((growth_rate * max_size - size) / (growth_rate - 1), size)


# [Written by Claude]
def _conductivity(material) -> float:
    """The (real, scalar) conductivity of a material in S/m, 0 if it has none."""
    try:
        return float(np.real(material.cond.value))
    except Exception:
        return 0.0


# [Written by Claude]
def _relative_permeability(material) -> float:
    """The real part of the (scalar) relative permeability of a material, at least 1."""
    try:
        return max(1.0, float(np.real(material.ur.value)))
    except Exception:
        return 1.0


# [Written by Claude]
def _max_curvature(dim: int, tag: int) -> float:
    """The largest curvature (1/radius, modelling units) of a curve or surface, sampled on its parametrization.

    Returns 0 for straight curves and flat faces.
    """
    lo, hi = gmsh.model.getParametrizationBounds(dim, tag)
    if dim == 1:
        params = np.linspace(lo[0], hi[0], 33)
    else:
        u = np.linspace(lo[0], hi[0], 9)
        v = np.linspace(lo[1], hi[1], 9)
        uu, vv = np.meshgrid(u, v)
        params = np.column_stack([uu.ravel(), vv.ravel()]).ravel()
    try:
        k = np.abs(np.asarray(gmsh.model.getCurvature(dim, tag, params), dtype=np.float64))
    except Exception:
        return 0.0
    k = k[np.isfinite(k)]
    return float(k.max()) if k.size else 0.0


class MeshError(Exception):
    pass


class Algorithm2D(Enum):
    MESHADAPT = 1
    AUTOMATIC = 2
    INITIAL_MESH_ONLY = 3
    DELAUNAY = 5
    FRONTAL_DELAUNAY = 6
    BAMG = 7
    FRONTAL_DELAUNAY_QUADS = 8
    PACKING_PARALLELOGRAMS = 9
    QUASI_STRUCTURED_QUAD = 11


# (1: Delaunay, 3: Initial mesh only, 4: Frontal, 7: MMG3D, 9: R-tree, 10: HXT)


class Algorithm3D(Enum):
    DELAUNAY = 1
    INITIAL_MESH_ONLY = 3
    FRONTAL = 4
    MMG3D = 7
    RTREE = 9
    HXT = 10


_DOM_TO_STR = {
    0: "point",
    1: "edge",
    2: "face",
    3: "volume",
}

T = TypeVar("T")



class Mesher:
    def __init__(self):
        """Manages the GMSH mesh size constraints and mesh generation of the model."""
        self.objects: list[GeoObject] = []
        self.size_definitions: list[tuple[int, float]] = []
        self.mesh_fields: list[int] = []
        self.max_mesh_fields: list[int] = []
        self.curved_boundary_segments: float = 10.0

        self._coarse_tags: list[int] = []

        # Wavelength-based size range set by set_frequency, in physical meters. Used as the default
        # maximum size by the size helpers below, which convert it to modelling units (x self._scale).
        self.min_size: float = None
        self.max_size: float = None
        self.periodic_cell: PeriodicCell = None

        self._scale: float = 1.0
        self.global_max_size: float | None = None  # physical meters, see set_global_max_size

        # [Written by Claude] Situational awareness of the initial mesh (see set_curvature_meshing,
        # set_conductor_meshing, set_gap_refinement and set_edge_refinement).
        self.wavelength: float | None = None  # free space wavelength at the highest frequency (physical meters)
        self.curvature_mode: str = "deviation"  # "deviation" (sag based) or "segments" (gmsh: N per 2π)
        self.curvature_min_segments: float = 6.0
        self.curvature_deviation: float | None = None  # physical meters, None: wavelength / 400
        self.coarse_conductors: bool = True
        self.conductor_threshold: float = 1e4  # S/m, above it a volume is a surface impedance (not solved inside)
        self.skin_depth_factor: float = 1.0
        self.gap_refinement: bool = False
        self.gap_quality: float = 2.0
        self.gap_ratio: float = 0.1
        self.edge_refinement: float | None = None
        # Pending Distance/Threshold refinements; merged into as few gmsh fields as possible at mesh time.
        self._dist_specs: list[dict] = []
        self.report: dict = {}

    @property
    def edge_tags(self) -> list[int]:
        """The tags of all edges in the model."""
        return [tag[1] for tag in gmsh.model.getEntities(1)]

    @property
    def face_tags(self) -> list[int]:
        """The tags of all faces in the model."""
        return [tag[1] for tag in gmsh.model.getEntities(2)]

    @property
    def node_tags(self) -> list[int]:
        """The tags of all points in the model."""
        return [tag[1] for tag in gmsh.model.getEntities(0)]

    @property
    def volumes(self) -> list[GeoVolume]:
        """All existing GeoVolume objects of the model."""
        return [
            obj for obj in self.objects if isinstance(obj, GeoVolume) and obj._exists
        ]

    @property
    def domain_boundary_face_tags(self) -> list[int]:
        """Get the face tags of the domain boundaries"""
        domain_tags = gmsh.model.getEntities(3)
        tags = gmsh.model.getBoundary(domain_tags, combined=True, oriented=False)
        return [int(tag[1]) for tag in tags]

    @property
    def domain_internal_face_tags(self) -> list[int]:
        """The tags of all faces that are not on the outer boundary of the domains."""
        alltags = self.face_tags
        boundary = self.domain_boundary_face_tags
        return [tag for tag in alltags if tag not in boundary]

    def _get_periodic_bcs(self) -> list[Periodic]:
        if self.periodic_cell is None:
            return []
        return self.periodic_cell._bcs

    def _check_ready(self) -> None:
        if self.max_size is None or self.min_size is None:
            raise MeshError(
                "Either maximum or minimum mesh size is undefined. Make sure \
                            to set the simulation frequency range before calling mesh instructions."
            )

    def _set_mesh_periodicity(
        self, face1: Selection, face2: Selection, lattice: np.ndarray
    ):
        translation = [
            1,0,0,lattice[0],
            0,1,0,lattice[1],
            0,0,1,lattice[2],
            0,0,0,1,
        ]
        gmsh.model.mesh.set_periodic(2, face2.tags, face1.tags, translation)

    def set_algorithm(self, 
                      algorithm: Algorithm3D,
                      nthreads: int = 1) -> None:

        """Set the GMSH 3D meshing algorithm.

        Args:
            algorithm (Algorithm3D): The meshing algorithm
            nthreads (int): The number of threads to use (HXT only if installed correctly). Default to 1
        """
        gmsh.option.setNumber("General.NumThreads", nthreads)
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm.value)

    def set_periodic_cell(
        self, cell: PeriodicCell, excluded_faces: Selection | None = None
    ):
        """Sets the periodic cell information based on the PeriodicCell class object

        Args:
            cell (PeriodicCell): The periodic cell
            excluded_faces (Selection | None, optional): Faces to exclude from the periodic face pairs. Defaults to None.
        """
        if excluded_faces is None:
            for f1, f2, lat in cell.cell_data():
                self._set_mesh_periodicity(f1, f2, lat)
        else:
            for f1, f2, lat in cell.cell_data():
                self._set_mesh_periodicity(
                    f1 - excluded_faces, f2 - excluded_faces, lat
                )
        self.periodic_cell = cell

    def _set_size_in_domain(self, tags: list[int], max_size: float, set_max: bool = False) -> None:
        """Define the size of the mesh inside a domain

        Args:
            tags (list[int]): The tags of the geometry
            max_size (float): The maximum size (in meters)
        """
        ctag = gmsh.model.mesh.field.add("Constant")
        gmsh.model.mesh.field.set_numbers(ctag, "VolumesList", tags)
        gmsh.model.mesh.field.set_number(ctag, "VIn", max_size)
        if not set_max:
            self.mesh_fields.append(ctag)
        else:
            gmsh.model.mesh.field.set_number(ctag, "IncludeBoundary", 0)
            gmsh.model.mesh.field.set_number(ctag, "VOut", 1e-9)
            self.max_mesh_fields.append(ctag)

    def _set_size_on_face(
        self, tags: list[int], max_size: float, set_max: bool = False
    ) -> None:
        """Define the size of the mesh on a face

        Args:
            tags (list[int]): The tags of the geometry
            max_size (float): The maximum size (in meters)
        """
        ctag = gmsh.model.mesh.field.add("Constant")
        gmsh.model.mesh.field.set_numbers(ctag, "SurfacesList", tags)
        gmsh.model.mesh.field.set_number(ctag, "VIn", max_size)
        if not set_max:
            self.mesh_fields.append(ctag)
        else:
            gmsh.model.mesh.field.set_number(ctag, "IncludeBoundary", 0)
            gmsh.model.mesh.field.set_number(ctag, "VOut", 1e-9)
            self.max_mesh_fields.append(ctag)

    def _set_size_on_edge(self, tags: list[int], max_size: float) -> None:
        """Define the size of the mesh on an edge

        Args:
            tags (list[int]): The tags of the geometry
            max_size (float): The maximum size (in meters)
        """
        ctag = gmsh.model.mesh.field.add("Constant")
        gmsh.model.mesh.field.set_numbers(ctag, "CurvesList", tags)
        gmsh.model.mesh.field.set_number(ctag, "VIn", max_size)
        self.mesh_fields.append(ctag)

    def _configure_bc_size(self, bcs: list[BoundaryCondition]) -> None:
        """Writes size constraints for the boundary conditions

        Args:
            bcs (list[BoundaryCondition]): List of all the boundary conditions
        """
        for bc in bcs:
            if bc._size_constraint is None:
                continue
            if bc.dim != 2:
                continue
            size = bc._size_constraint
            if bc._size_constraint_is_physical:
                size *= self._scale  # physical length -> modelling units
            logger.debug(
                f"Setting size constraint for {bc} of size {size * 1000:.2f}mm"
            )
            self.set_face_size(bc.selection, size)

    def _configure_coarse_size(self):

        tag = gmsh.model.mesh.field.add("Max")
        maxval_tag = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(maxval_tag, "F", "100")
        gmsh.model.mesh.field.setNumbers(tag,"FieldsList",[maxval_tag,],)
        gmsh.model.mesh.field.setAsBackgroundMesh(tag)
        self._coarse_tags = (tag, maxval_tag)

    def set_global_max_size(self, size: float | None) -> None:
        """Sets an upper limit for the mesh element size everywhere in the model.

        The size is a physical length in meters. It is multiplied by the model scale factor
        (Simulation.set_scale_factor) internally. The wavelength-based default sizes can be much larger
        than electrically small models (e.g. on-chip structures), in which case this limit is what
        sets the mesh density away from small geometric features.

        Args:
            size (float | None): Maximum element size in meters. None removes the limit.
        """
        self.global_max_size = size

    def _configure_mesh_size(self, discretizer: Callable, resolution: float):
        """Defines the mesh sizes based on a discretization callable.
        The discretizer must take a material and return a maximum
        size for that material.

        Args:
            discretizer (Callable): The discretization function
            resolution (float): The resolution
        """
        logger.debug("Starting initial mesh size computation.")

        if self.curvature_mode == "segments":
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", self.curved_boundary_segments)
        else:
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

        # Global upper limit on every element (gmsh default 1e22 = no limit). Always set, so a limit
        # from a previous model does not leak into this one through gmsh's global options.
        if self.global_max_size is not None:
            gmsh.option.setNumber("Mesh.MeshSizeMax", self.global_max_size * self._scale)
            logger.info(f"Global maximum mesh size: {self.global_max_size * 1e6:.3g} um (physical)")
        else:
            gmsh.option.setNumber("Mesh.MeshSizeMax", 1e22)

        for tag in self._coarse_tags:
            gmsh.model.mesh.field.remove(tag)
            self._coarse_tags = []

        dimtags = gmsh.model.occ.get_entities(2)
        for dim, tag in dimtags:
            gmsh.model.mesh.setSizeFromBoundary(2, tag, 0)

        mintag = gmsh.model.mesh.field.add("Min")

        size_mapping = dict()

        for obj in self.objects:
            if obj.dim != 2:
                continue
            if obj.max_meshsize <= 1e9:
                continue
            self._set_size_on_face(obj.tags, obj.max_meshsize)

        for obj in sorted(self.objects, key=lambda x: x._priority):
            if obj.dim != 3:
                continue
            if obj._unset_constraints:
                self.unset_constraints(obj.dimtags)

            size = self._scale*discretizer(obj.material) * resolution * obj.mesh_multiplier
            size = min(size, obj.max_meshsize)
            if self.global_max_size is not None:
                size = min(size, self.global_max_size * self._scale)

            for dimtag in obj.dimtags:
                size_mapping[dimtag] = size

            # [Written by Claude] Conductors above conductor_threshold are surface impedances: the field inside them
            # is not needed, so their interior is meshed at the free space wavelength size (the boundary keeps the
            # sizes of its neighbours). Below the threshold the field is solved inside, and the boundary layer is
            # refined to the skin depth where that is smaller than the wavelength size.
            cond = _conductivity(obj.material)
            if self.coarse_conductors and cond > self.conductor_threshold and not obj._unset_constraints:
                coarse = self.max_size * self._scale if self.max_size is not None else size
                if self.global_max_size is not None:
                    coarse = min(coarse, self.global_max_size * self._scale)
                self._set_size_in_domain(list(obj.tags), max(coarse, size), set_max=True)
                self.report.setdefault("coarse_conductors", []).append(list(obj.tags))
            elif 0 < cond <= self.conductor_threshold and self.wavelength is not None:
                omega = 2 * np.pi * 299792458 / self.wavelength
                urmax = _relative_permeability(obj.material)
                delta = np.sqrt(2 / (omega * 4e-7 * np.pi * urmax * cond)) * self._scale
                h_skin = max(self.skin_depth_factor * delta, size / 10)
                if h_skin < size:
                    faces = [t for _, t in gmsh.model.getBoundary(obj.dimtags, combined=True, oriented=False)]
                    self._add_distance_spec("surfaces", faces, h_skin, size, delta, delta + _growth_distance(h_skin, size))
                    self.report.setdefault("skin_depth", []).append((list(obj.tags), h_skin / self._scale))

        for (dim, tag), size in size_mapping.items():
            
            if dim == 2:
                logger.debug(
                    f"Somehow setting mesh size:{1000 * size:.3f}mm on boundary: {tag}"
                )
                self._set_size_on_face([tag,],size,)
            if dim == 3:
                logger.debug(f"Setting mesh size:{1000 * size:.3f}mm in domains: {tag}")
                self._set_size_in_domain([tag,],size,)

        if self.curvature_mode != "segments":
            self._configure_curvature_size()
        if self.gap_refinement:
            self._configure_gap_size()
        if self.edge_refinement is not None:
            self._configure_edge_size()
        self._build_distance_fields()

        gmsh.model.mesh.field.setNumbers(
            mintag, "FieldsList", self.mesh_fields
        )

        if len(self.max_mesh_fields) > 0:
            maxtag = gmsh.model.mesh.field.add("Max")
            gmsh.model.mesh.field.setNumbers(
                maxtag,
                "FieldsList",
                self.max_mesh_fields
                + [mintag,],
            )
            gmsh.model.mesh.field.setAsBackgroundMesh(maxtag)
        else:
            gmsh.model.mesh.field.setAsBackgroundMesh(mintag)

        for tag, size in self.size_definitions:
            logger.debug(
                f"Setting aux size definition: {1000 * size:.3f}mm in domain {tag}."
            )
            gmsh.model.mesh.setSize([tag,],size,)

    # ------------------------------------------------------------------------------------------------------------
    # [Written by Claude] Situational awareness of the initial mesh
    # ------------------------------------------------------------------------------------------------------------

    def set_curvature_meshing(
        self,
        mode: str = "deviation",
        segments: float = 10.0,
        min_segments: float = 6.0,
        deviation: float | None = None,
    ) -> None:
        """How curved curves and faces are meshed.

        "segments" is the gmsh rule: segments elements per 2π of curvature, whatever the radius. Small radii
        (fillets, via barrels, pins) then get very small elements that have nothing to do with the wavelength.

        "deviation" (default) bounds the chord deviation (sag) instead, as AEDT's surface approximation does: the
        size h = √(8·R·δ) for a radius R and a deviation δ, but never finer than the "segments" rule and never
        coarser than min_segments per 2π. Large radii are meshed as before, small ones more coarsely. Adaptive mesh
        refinement projects new nodes onto the exact geometry, so curved faces that matter are refined later.

        Args:
            mode (str): "deviation" or "segments". Defaults to "deviation".
            segments (float): Elements per 2π of curvature (the finest curvature sizing). Defaults to 10.
            min_segments (float): The fewest elements per 2π of curvature. Defaults to 6.
            deviation (float | None): The chord deviation in meters. None uses wavelength / 400.
        """
        if mode not in ("deviation", "segments"):
            raise MeshError(f"Unknown curvature meshing mode {mode!r}, use 'deviation' or 'segments'.")
        self.curvature_mode = mode
        self.curved_boundary_segments = segments
        self.curvature_min_segments = min_segments
        self.curvature_deviation = deviation

    def set_conductor_meshing(self, coarse: bool = True, threshold: float = 1e4, skin_depth_factor: float = 1.0) -> None:
        """How conducting volumes are meshed.

        Volumes with a conductivity above threshold are modelled by a surface impedance, so the field inside them is
        not needed: with coarse=True their interior is meshed at the free space wavelength size. Below the threshold
        the field is solved inside the volume, and the mesh at its boundary is refined to skin_depth_factor skin
        depths where that is finer than the wavelength size (at most 10 times finer).

        Args:
            coarse (bool): Coarse interior of good conductors. Defaults to True.
            threshold (float): The conductivity (S/m) above which a volume is a surface impedance. Defaults to 1e4.
            skin_depth_factor (float): The element size at the boundary of a lossy volume in skin depths.
        """
        self.coarse_conductors = coarse
        self.conductor_threshold = threshold
        self.skin_depth_factor = skin_depth_factor

    def set_gap_refinement(self, enabled: bool = True, quality: float = 2.0, ratio: float = 0.1) -> None:
        """Refine the mesh along narrow gaps between different conductors (coupled lines, CPW slots, capacitor gaps).

        The boundary curves of conducting objects (conducting sheets and the faces of conducting volumes; not the
        PEC walls of the domain) are grouped into conductors (faces that share a curve). A curve closer than ratio
        times the wavelength size to another conductor, without touching it, gets the size gap / quality, so the gap
        is meshed with about quality elements across instead of one.

        Args:
            enabled (bool): Defaults to True.
            quality (float): Elements across a gap. Defaults to 2.
            ratio (float): Gaps narrower than ratio * the wavelength size are refined. Defaults to 0.1.
        """
        self.gap_refinement = enabled
        self.gap_quality = quality
        self.gap_ratio = ratio

    def set_edge_refinement(self, factor: float | None = 0.1) -> None:
        """Refine the mesh along the edges of all conducting sheets to factor times the wavelength size.

        Off by default: the error estimate of adaptive mesh refinement finds the edges that matter.

        Args:
            factor (float | None): The size at the edges relative to the wavelength size. None switches it off.
        """
        self.edge_refinement = factor

    def _is_conductor(self, material) -> bool:
        return _conductivity(material) > self.conductor_threshold

    def _add_distance_spec(
        self, kind: str, tags: list[int], size: float, max_size: float, dist_min: float, dist_max: float
    ) -> None:
        """Queue a Distance + Threshold refinement (modelling units). Built by _build_distance_fields."""
        tags = [int(t) for t in tags]
        if not tags:
            return
        self._dist_specs.append(
            dict(kind=kind, tags=tags, size=float(size), max_size=float(max_size), dmin=float(dist_min),
                 dmax=float(max(dist_max, dist_min * 1.0001)))
        )

    def _build_distance_fields(self) -> None:
        """Turn the queued Distance refinements into gmsh fields, one Distance + Threshold pair per distinct
        (kind, size, max size, distances). gmsh evaluates every field at every size query, so a few hundred trace
        and boundary refinements in separate fields made the size evaluation the slowest part of meshing."""
        groups: dict[tuple, list[int]] = {}
        for spec in self._dist_specs:
            key = (spec["kind"],) + tuple(float(f"{spec[k]:.4g}") for k in ("size", "max_size", "dmin", "dmax"))
            groups.setdefault(key, []).extend(spec["tags"])
        self.report["distance_specs"] = len(self._dist_specs)
        self.report["distance_fields"] = len(groups)
        for (kind, size, max_size, dmin, dmax), tags in groups.items():
            tags = sorted(set(tags))
            disttag = gmsh.model.mesh.field.add("Distance")
            if kind == "curves":
                gmsh.model.mesh.field.setNumbers(disttag, "CurvesList", tags)
                gmsh.model.mesh.field.setNumber(disttag, "Sampling", _curve_sampling(tags, size))
            else:
                gmsh.model.mesh.field.setNumbers(disttag, "SurfacesList", tags)
                gmsh.model.mesh.field.setNumber(disttag, "Sampling", 100)
            thtag = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(thtag, "InField", disttag)
            gmsh.model.mesh.field.setNumber(thtag, "SizeMin", size)
            gmsh.model.mesh.field.setNumber(thtag, "SizeMax", max_size)
            gmsh.model.mesh.field.setNumber(thtag, "DistMin", dmin)
            gmsh.model.mesh.field.setNumber(thtag, "DistMax", dmax)
            self.mesh_fields.append(thtag)
        self._dist_specs = []

    def _configure_curvature_size(self) -> None:
        """Curvature sizing by chord deviation (see set_curvature_meshing), one Constant field per size class."""
        if self.wavelength is None and self.curvature_deviation is None:
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", self.curved_boundary_segments)
            return
        delta = self.curvature_deviation if self.curvature_deviation is not None else self.wavelength / 400
        delta *= self._scale
        hmax = self.max_size * self._scale if self.max_size is not None else np.inf
        buckets: dict[tuple[int, float], list[int]] = {}
        n_coarser = 0
        for dim in (1, 2):
            for _, tag in gmsh.model.getEntities(dim):
                kmax = _max_curvature(dim, tag)
                if kmax <= 0:
                    continue
                R = 1 / kmax
                h_fine = 2 * np.pi * R / self.curved_boundary_segments
                h_coarse = 2 * np.pi * R / self.curvature_min_segments
                h = min(h_coarse, max(h_fine, np.sqrt(8 * R * delta)))
                if h >= hmax:
                    continue
                n_coarser += h > h_fine * 1.01
                key = (dim, float(f"{h:.2g}"))
                buckets.setdefault(key, []).append(tag)
        for (dim, h), tags in buckets.items():
            ctag = gmsh.model.mesh.field.add("Constant")
            gmsh.model.mesh.field.set_numbers(ctag, "CurvesList" if dim == 1 else "SurfacesList", tags)
            gmsh.model.mesh.field.set_number(ctag, "VIn", h)
            self.mesh_fields.append(ctag)
        self.report["curvature_fields"] = len(buckets)
        self.report["curvature_coarser_entities"] = int(n_coarser)

    def _conductor_faces(self) -> list[int]:
        """The tags of all conducting faces of objects: conducting sheets and the boundary of conducting volumes."""
        faces = set()
        for obj in self.objects:
            if not getattr(obj, "_exists", True) or not self._is_conductor(obj.material):
                continue
            if obj.dim == 2:
                faces.update(int(t) for t in obj.tags)
            elif obj.dim == 3:
                faces.update(int(t) for _, t in gmsh.model.getBoundary(obj.dimtags, combined=True, oriented=False))
        existing = set(self.face_tags)
        return sorted(faces & existing)

    def _configure_gap_size(self) -> None:
        """Refine curves of conductors that are close to another conductor (see set_gap_refinement)."""
        from scipy.spatial import cKDTree

        if self.max_size is None:
            return
        hmax = self.max_size * self._scale
        faces = self._conductor_faces()
        if len(faces) < 2:
            return
        face_curves = {f: [abs(int(c[1])) for c in gmsh.model.getBoundary([(2, f)], combined=False, oriented=False)] for f in faces}
        # Conductors: faces connected through shared curves (union-find)
        parent = {f: f for f in faces}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        curve_faces: dict[int, list[int]] = {}
        for f, cs in face_curves.items():
            for c in cs:
                curve_faces.setdefault(c, []).append(f)
        for fs in curve_faces.values():
            for f in fs[1:]:
                parent[find(f)] = find(fs[0])
        curve_comp = {c: find(fs[0]) for c, fs in curve_faces.items()}
        comps = sorted(set(curve_comp.values()))
        if len(comps) < 2:
            return
        # Sample every curve at a spacing of a fraction of the gaps we look for
        spacing = self.gap_ratio * hmax / 8
        pts: dict[int, np.ndarray] = {}
        for c in curve_comp:
            lo, hi = gmsh.model.getParametrizationBounds(1, c)
            length = gmsh.model.occ.getMass(1, c)
            n = int(min(2000, max(5, np.ceil(length / spacing) + 1)))
            xyz = np.asarray(gmsh.model.getValue(1, c, np.linspace(lo[0], hi[0], n))).reshape(-1, 3)
            pts[c] = xyz
        comp_pts = {k: np.concatenate([pts[c] for c in pts if curve_comp[c] == k]) for k in comps}
        trees = {k: cKDTree(v) for k, v in comp_pts.items()}
        n_refined = 0
        touch = 1e-6 * hmax
        for c, xyz in pts.items():
            k = curve_comp[c]
            d = np.min(np.stack([trees[j].query(xyz)[0] for j in comps if j != k]), axis=0)
            # A curve that touches another conductor is a contact, not a gap
            if np.min(d) <= touch:
                continue
            near = d < self.gap_ratio * hmax
            if not np.any(near):
                continue
            gap = float(np.min(d[near]))
            size = gap / self.gap_quality
            # Only the part of the curve along the gap: a box around its near points, grown by the gap width
            lo = xyz[near].min(axis=0) - gap
            hi = xyz[near].max(axis=0) + gap
            btag = gmsh.model.mesh.field.add("Box")
            for name, val in zip(("XMin", "YMin", "ZMin", "XMax", "YMax", "ZMax"), (*lo, *hi)):
                gmsh.model.mesh.field.setNumber(btag, name, float(val))
            gmsh.model.mesh.field.setNumber(btag, "VIn", size)
            gmsh.model.mesh.field.setNumber(btag, "VOut", hmax)
            gmsh.model.mesh.field.setNumber(btag, "Thickness", _growth_distance(size, hmax))
            self.mesh_fields.append(btag)
            n_refined += 1
        self.report["gap_curves"] = n_refined

    def _configure_edge_size(self) -> None:
        """Refine the boundary curves of all conducting sheets (see set_edge_refinement)."""
        if self.max_size is None:
            return
        hmax = self.max_size * self._scale
        size = self.edge_refinement * hmax
        curves = set()
        for obj in self.objects:
            if obj.dim == 2 and getattr(obj, "_exists", True) and self._is_conductor(obj.material):
                curves.update(abs(int(c[1])) for c in gmsh.model.getBoundary(obj.dimtags, combined=False, oriented=False))
        if curves:
            self._add_distance_spec("curves", sorted(curves), size, hmax, size, _growth_distance(size, hmax))
        self.report["edge_curves"] = len(curves)


    def _fix_curved_boundary_meshing(self) -> None:
        """Fix the meshing on curved boundaries by setting a finer mesh on edges"""
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 10)

    def set_curved_boundary_meshing(self, factor: float = 10) -> None:
        """Set the meshing on curved boundaries by setting a finer mesh on edges

        Args:
            factor (float, optional): The factor to reduce the mesh size on curved edges. Defaults to 10.
        """
        self.curved_boundary_segments = factor

    def unset_constraints(self, dimtags: list[tuple[int, int]]):
        """Unset the mesh constraints for the given dimension tags.

        Args:
            dimtags (list[tuple[int, int]]): The (dim, tag) pairs
        """
        logger.trace(f"Unsetting mesh size constraint for domains: {dimtags}")
        for dimtag in dimtags:
            gmsh.model.mesh.setSizeFromBoundary(dimtag[0], dimtag[1], 0)


    def set_boundary_size(
        self,
        boundary: GeoObject | Selection | Iterable,
        size: float,
        growth_rate: float = 3,
        max_size: float | None = None,
    ) -> None:
        """Refine the mesh size along the boundary of a conducting surface

        The growth rate determines how quickly the mesh size is allowed to increase away from the face boundary.

        Args:
            boundary (GeoObject | Selection | Iterable): The boundary/surface object to refine the mesh on
            size (float): The mesh size limit in meters
            growth_rate (float, optional): The mesh growth rate. Defaults to 3.
            max_size (float, optional): The maximum mesh size. Defaults to None.
        """
        if isinstance(boundary, Iterable):
            for bound in boundary:
                self.set_boundary_size(bound, size, growth_rate, max_size)
            return

        dimtags = boundary.dimtags

        if max_size is None:
            self._check_ready()
            max_size = self.max_size * self._scale  # physical -> modelling units

        growth_distance = (growth_rate * max_size - size) / (growth_rate - 1)
        logger.debug(
            f"Setting boundary size for region {dimtags} to {size * 1000:.3f}mm, GR={growth_rate:.3f}, dist={growth_distance * 1000:.2f}mm, Max={max_size * 1000:.3f}mm"
        )

        nodes = gmsh.model.getBoundary(
            dimtags, combined=False, oriented=False, recursive=False
        )

        tags = [abs(int(n[1])) for n in nodes]
        if boundary.dim == 2:
            self._add_distance_spec("curves", tags, size, max_size, size, growth_distance)
        if boundary.dim == 3:
            self._add_distance_spec("surfaces", tags, size, max_size, size, growth_distance)

    def set_trace_refinement(
        self,
        obj: GeoSurface | FaceSelection | Iterable,
        qualtity_factor: float = 3.0,
        growth_rate: float = 3.0,
        min_size: float = 1e-5,
        max_size: float | None = None,
        edge_size: float | None = None,
        min_overlap: float = 0.75,
    ):
        """Performs an intelligent size constraint refinement for stripline edge gaps based on the distance between them.

        This algorithm looks for parallel stripline edges and refines the mesh size around them iff the
        they are at minimum overlapping by at least 75%(default) and not too close.
        The mesh edge size constraint will be the distance between the line segments divided by the quality factor.
        Args:
            obj (GeoSurface | FaceSelection | Iterable): The trace or set of traces to refine
            qualtity_factor (float, optional): How much to refine. Greater means finer mesh. Defaults to 3.0.
            growth_rate (float, optional): How quickly the mesh size is allowed to grow. Defaults to 3.0.
            min_size (float, optional): The minimum size of the mesh in meters. Defaults to 1e-5.
            max_size (float | None, optional): The maximum size to constrain to. Defaults to None.
            edge_size (float | None, optional): If given, an additional boundary mesh size constraint on the trace edges. Defaults to None.
            min_overlap (float, optional): The minimum overlap for two edges to be refined. Defaults to 0.75 = 75%

        Raises:
            MeshError: _description_
        """
        from collections import defaultdict

        if max_size is None:
            self._check_ready()
            max_size = self.max_size * self._scale  # physical -> modelling units

        if isinstance(obj, Iterable):
            from .geometry import select

            obj = select(*obj)

        if obj.dim != 2:
            raise MeshError(
                'Can only do trace refinement for 2D structures. In case of thick metal traces, use the bottom layer with .face("-z")'
            )

        edge_dimtags = gmsh.model.get_boundary(obj.dimtags, True, False)
        edges = [t for d, t in edge_dimtags if d == 1]
        edge_nodes: dict[int, tuple[int, int]] = {
            tag: gmsh.model.get_boundary([(1, tag),],True, False,False)
            for tag in edges
        }

        edges = dict()
        for edgetag, (dt1, dt2) in edge_nodes.items():
            xyz1 = np.array([gmsh.model.get_value(0, dt1[1], [])]).squeeze()
            xyz2 = np.array([gmsh.model.get_value(0, dt2[1], [])]).squeeze()
            edgedir = (xyz2 - xyz1) / np.linalg.norm(xyz2 - xyz1)
            edge_nodes[edgetag] = (xyz1, xyz2, edgedir)

        sizes = defaultdict(lambda: 1e9)
        for t1, (p11, p12, e1) in edge_nodes.items():
            for t2, (p21, p22, e2) in edge_nodes.items():
                if t1 == t2:
                    continue
                if np.abs(np.dot(e1, e2)) < 0.7:
                    continue
                # Lines are parallel
                a = e1
                b = p21 - p11
                du = np.cross(a, np.cross(a, b))
                du = du / (np.linalg.norm(du) + 1e-12)
                line_dist = np.abs(np.dot(du, b))
                if line_dist < min_size:
                    continue
                c1 = (p11 + p12) / 2
                c2 = (p21 + p22) / 2
                dl = np.linalg.norm(c2 - c1)
                l1 = np.linalg.norm(p12 - p11)
                l2 = np.linalg.norm(p22 - p21)
                if dl < 2 * l1 * (1 - min_overlap):
                    sizes[t1] = min(
                        sizes[t1], max(min_size, line_dist / qualtity_factor)
                    )
                if dl < 2 * l2 * (1 - min_overlap):
                    sizes[t2] = min(
                        sizes[t2], max(min_size, line_dist / qualtity_factor)
                    )
        
        if isinstance(edge_size, (float,int)):
            self.set_boundary_size(obj, edge_size, growth_rate=growth_rate)

        for edge_tag, size in sizes.items():
            if size == 1e9:
                continue
            growth_distance = (growth_rate * max_size - size) / (growth_rate - 1)

            self._add_distance_spec("curves", [edge_tag], size, max_size, size / 2, growth_distance)

    def set_domain_size(self, obj: GeoObject | Selection, size: float):
        """Manually set the maximum element size inside a domain

        Args:
            obj (GeoObject | Selection): The volumetric domain
            size (float): The maximum mesh size
        """
        if obj.dim != 3:
            logger.warning("Provided object is not a volume.")
            if obj.dim == 2:
                logger.warning("Forwarding to set_face_size")
                self.set_face_size(obj, size)
                return
        logger.debug(f"Setting size {size * 1000:.3f}mm for object {obj}")
        self._set_size_in_domain(obj.tags, size)

    def set_face_size(self, obj: GeoSurface | Selection, size: float):
        """Manually set the maximum element size on a face

        Args:
            obj (GeoSurface | Selection): The surface domain
            size (float): The maximum size
        """
        if obj.dim != 2:
            logger.warning("Provided object is not a surface.")
            if obj.dim == 3:
                logger.warning("Forwarding to set_domain_size")
                self.set_domain_size(obj, size)
                return

        logger.debug(f"Setting size {size * 1000:.3f}mm for face {obj}")
        self._set_size_on_face(obj.tags, size)

    def set_pec_face(self, obj: GeoSurface | Selection, size: float = -1) -> None:
        """Sets the size on PEC faces to be very coarse to save computational time.

        Args:
            obj (GeoSurface | Selection): The surface domain
            size (float): The maximum size
        """
        if size < 0:
            size = self.max_size * self._scale  # physical -> modelling units
        if obj.dim != 2:
            raise MeshError("Provided object is not a surface.")

            
        logger.debug(f"Setting PEC size {size * 1000:.3f}mm for face {obj}")
        self._set_size_on_face(obj.tags, size, True)

    def set_pec_domain(self, obj: GeoObject | Selection, size: float = -1) -> None:
            """Sets the size on PEC faces to be very coarse to save computational time.
    
            Args:
                obj (GeoObject | Selection): The volumetric domain
                size (float): The maximum size
            """
            if size < 0:
                size = self.max_size * self._scale  # physical -> modelling units
            if obj.dim != 3:
                raise MeshError("Provided object is not a domain.")
    
            logger.debug(f"Setting PEC size {size * 1000:.3f}mm for face {obj}")
            self._set_size_in_domain(obj.tags, size, True)

    def set_size(self, obj: GeoObject, size: float) -> None:
        """Manually set the size in or on an object

        Args:
            obj (GeoObject): The object to change the size for
            size (float): The maximum mesh edge size
        """
        if obj.dim == 2:
            self._set_size_on_face(obj.tags, size)
        elif obj.dim == 3:
            self._set_size_in_domain(obj.tags, size)
        elif obj.dim == 1:
            self._set_size_on_edge(obj.tags, size)
        elif obj.dim == 0:
            self._set_size_on_point(obj.tags, size)

    def refine_conductor_edge(self, dimtags: list[tuple[int, int]], size):
        """Refine the mesh near the edges of conductor surfaces.

        The mesh size is limited to size up to 0.2 size away from the edges and grows to the
        global size at 5 size away.

        Args:
            dimtags (list[tuple[int, int]]): The (dim, tag) pairs of the conductor surfaces
            size (float): The mesh size at the edges
        """
        nodes = gmsh.model.getBoundary(dimtags, combined=False, oriented=False, recursive=False)

        # for node in nodes:
        #     pcoords = np.linspace(0, 0.5, 10)
        #     gmsh.model.mesh.setSizeAtParametricPoints(node[0], node[1], pcoords, size*np.ones_like(pcoords))
        #     #self.size_definitions.append((node, size))
        # gmsh.model.mesh.setSizeFromBoundary(dimtag[0], dimtag[1], 0)

        # [Written by Claude] Queued, merged with other distance refinements at mesh time.
        # SizeMin at the edges up to 0.2 size away, growing to 100 (no limit) at 5 size away.
        self._add_distance_spec("curves", [abs(int(n[1])) for n in nodes], size, 100, 0.2 * size, 5 * size)

        for dimtag in dimtags:
            gmsh.model.mesh.setSizeFromBoundary(dimtag[0], dimtag[1], 0)

    