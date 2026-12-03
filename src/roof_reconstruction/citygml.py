"""CityGML 2.0 serialization for reconstructed LoD2 buildings."""

from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .models import ReconstructionResult

NS = {
    "core": "http://www.opengis.net/citygml/2.0",
    "gml": "http://www.opengis.net/gml",
    "bldg": "http://www.opengis.net/citygml/building/2.0",
}
for prefix, uri in NS.items():
    ET.register_namespace(prefix, uri)


def _q(prefix: str, name: str) -> str:
    return f"{{{NS[prefix]}}}{name}"


def _surface(parent, kind: str, surface_id: str, coordinates: np.ndarray, srs_name: str | None):
    bounded = ET.SubElement(parent, _q("bldg", "boundedBy"))
    surface = ET.SubElement(bounded, _q("bldg", kind), {_q("gml", "id"): surface_id})
    lod = ET.SubElement(surface, _q("bldg", "lod2MultiSurface"))
    attributes = {"srsDimension": "3"}
    if srs_name:
        attributes["srsName"] = srs_name
    multi = ET.SubElement(lod, _q("gml", "MultiSurface"), attributes)
    member = ET.SubElement(multi, _q("gml", "surfaceMember"))
    polygon = ET.SubElement(member, _q("gml", "Polygon"), {_q("gml", "id"): f"{surface_id}-poly"})
    exterior = ET.SubElement(polygon, _q("gml", "exterior"))
    ring = ET.SubElement(exterior, _q("gml", "LinearRing"))
    pos_list = ET.SubElement(ring, _q("gml", "posList"), {"srsDimension": "3"})
    closed = (
        coordinates
        if np.array_equal(coordinates[0], coordinates[-1])
        else np.vstack((coordinates, coordinates[0]))
    )
    pos_list.text = " ".join(f"{value:.3f}" for value in closed.ravel())


def write_citygml(result: ReconstructionResult, path: str | Path, srs_name: str | None = None) -> None:
    root = ET.Element(_q("core", "CityModel"))
    ET.SubElement(root, _q("core", "creationDate")).text = date.today().isoformat()
    member = ET.SubElement(root, _q("core", "cityObjectMember"))
    building = ET.SubElement(member, _q("bldg", "Building"), {_q("gml", "id"): f"building-{result.building_id}"})
    for index, face in enumerate(result.faces):
        _surface(building, "RoofSurface", f"roof-{result.building_id}-{index}", face.coordinates, srs_name)
    for index, wall in enumerate(result.walls):
        _surface(building, "WallSurface", f"wall-{result.building_id}-{index}", wall, srs_name)
    ET.indent(root, space="  ")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

