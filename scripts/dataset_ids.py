"""
Smart Park — Immutable identifiers for images and vehicle instances.

Every image and every annotated vehicle has a permanent identifier:

    image_id    = campusA_s01_img0042
    instance_id = campusA_s01_img0042_obj007

`campusA` names the site and `s01` the capture session, so data from later
sites and sessions (for example the railway station, `railwayA_s01`) can be
added without renumbering anything.

The attribute table (attributes.csv) and the polygon export (labels/*.txt)
were produced separately by CVAT and carry no shared key: the polygon on line
k of an image's label file belongs to the attribute row with object_id k.
That positional correspondence is resolved exactly once, here, when the IDs
are assigned. It was validated by the permutation test in
scripts/dataset_checks.py (AUC 0.018 against a within-image shuffled null of
0.412, p = 0.0025). Everything downstream -- the release package, the
per-vehicle evaluation records -- joins on instance_id and never on position.
"""

import re
from pathlib import Path

SITE = "campusA"
SESSION = "s01"
_PHOTO = re.compile(r"photo_(\d+)_")


def image_id(image_name: str, site: str = SITE, session: str = SESSION) -> str:
    """campusA_s01_img0042 for photo_42_<timestamp>.jpg."""
    m = _PHOTO.match(Path(image_name).name)
    if not m:
        raise ValueError(f"unrecognised image name {image_name!r}")
    return f"{site}_{session}_img{int(m.group(1)):04d}"


def instance_id(image_name: str, object_id, site: str = SITE, session: str = SESSION) -> str:
    """campusA_s01_img0042_obj007 for CVAT object_id 7 of that image."""
    return f"{image_id(image_name, site, session)}_obj{int(object_id):03d}"
