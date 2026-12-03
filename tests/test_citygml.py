from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import Polygon

from roof_reconstruction.citygml import NS, write_citygml
from roof_reconstruction.models import ReconstructionResult, RoofFace


def test_citygml_contains_closed_roof_and_wall_rings(tmp_path):
    footprint = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])
    roof = np.array([[0, 0, 4], [2, 0, 4], [2, 2, 4], [0, 2, 4]], dtype=float)
    wall = np.array([[0, 0, 0], [2, 0, 0], [2, 0, 4], [0, 0, 4]], dtype=float)
    face = RoofFace(footprint, 0, roof, 10, 0.01)
    result = ReconstructionResult("42", footprint, faces=[face], walls=[wall])
    output = tmp_path / "model.gml"

    write_citygml(result, output, "EPSG:25832")
    root = ET.parse(output).getroot()
    roofs = root.findall(".//bldg:RoofSurface", NS)
    walls = root.findall(".//bldg:WallSurface", NS)
    position_lists = root.findall(".//gml:posList", NS)

    assert len(roofs) == len(walls) == 1
    assert root.find(".//bldg:Building", NS).attrib[f"{{{NS['gml']}}}id"] == "building-42"
    for positions in position_lists:
        values = [float(value) for value in positions.text.split()]
        assert values[:3] == values[-3:]

