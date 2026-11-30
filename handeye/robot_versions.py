"""Robot assets and recording identity shared by the workbench and Isaac."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parents[1] / "Tianji"
DEFAULT_VERSION = "696"


@dataclass(frozen=True)
class RobotVersion:
    version: str
    model_id: str
    urdf_path: Path
    appearance_path: Path
    scene_path: Path

    @cached_property
    def urdf_sha256(self):
        return sha256(self.urdf_path.read_bytes()).hexdigest()

    @cached_property
    def appearance_sha256(self):
        return sha256(self.appearance_path.read_bytes()).hexdigest()

    def metadata(self):
        return dict(robot_version=self.version, model_id=self.model_id, urdf_sha256=self.urdf_sha256)

    def matches(self, metadata):
        return (str(metadata.get("robot_version", self.version)) == self.version
                and metadata.get("model_id") == self.model_id
                and metadata.get("urdf_sha256") == self.urdf_sha256)

    def dataset_path(self, legacy_path):
        """Retain existing 809 banks and give each other model its own sibling bank."""
        return legacy_path if self.version == "809" else legacy_path.with_name(f"{legacy_path.name}_{self.version}")

    @property
    def online_quality_rule_path(self):
        filename = "online_quality_default.json" if self.version == "809" else f"online_quality_default_{self.version}.json"
        return Path(__file__).with_name(filename)


_MODELS = {
    "696": RobotVersion("696", "tianji_m6_ccs_696_v4", MODEL_DIR / "tianji_696.urdf",
                        MODEL_DIR / "tianji_696.urdf", MODEL_DIR / "HandEye_Lab_696.usdc"),
    "809": RobotVersion("809", "tianji_m6_v4", MODEL_DIR / "tianji.urdf",
                        MODEL_DIR / "tianji_full_appearance.urdf", MODEL_DIR / "HandEye_Lab.usda"),
}
ROBOT_VERSIONS = tuple(_MODELS)


def get_robot_version(version=None):
    if isinstance(version, RobotVersion):
        return version
    key = DEFAULT_VERSION if version is None else str(version)
    if key not in _MODELS:
        raise ValueError(f"未知机械臂型号 {key}，请选择 696 或 809。")
    return _MODELS[key]


def version_from_metadata(metadata):
    """Resolve current records and pre-selector 809 records from their original fingerprint."""
    for model in _MODELS.values():
        if model.matches(metadata):
            return model
    raise ValueError("记录的机械臂型号或 URDF 指纹与当前模型不符。")


def add_robot_argument(parser):
    parser.add_argument("--robot-version", choices=ROBOT_VERSIONS, default=DEFAULT_VERSION,
                        help="DAX-mounted Marvin arm reach in mm (default: 696)")
