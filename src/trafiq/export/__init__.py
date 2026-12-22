from trafiq.export.coco import read_coco, write_coco
from trafiq.export.cvat import read_cvat_xml, write_cvat_xml
from trafiq.export.kitti import read_kitti, write_kitti
from trafiq.export.yolo import read_yolo, write_yolo

WRITERS = {
    "cvat": write_cvat_xml,
    "coco": write_coco,
    "yolo": write_yolo,
    "kitti": write_kitti,
}
READERS = {
    "cvat": read_cvat_xml,
    "coco": read_coco,
    "yolo": read_yolo,
    "kitti": read_kitti,
}

__all__ = [
    "READERS", "WRITERS",
    "read_coco", "read_cvat_xml", "read_kitti", "read_yolo",
    "write_coco", "write_cvat_xml", "write_kitti", "write_yolo",
]
