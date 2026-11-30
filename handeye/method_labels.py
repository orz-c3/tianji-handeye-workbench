"""CRV names shared by the workbench, capture configuration and reports."""

CRV_LABELS = {
    "crv_board_pose": "CRV",
    "crv_board_pose_quality": "CRV＋质量评分（消融）",
    "crv_board_pose_anneal": "CRV＋退火（消融）",
    "crv_board_pose_quality_anneal": "CRV＋质量评分＋退火（最终）",
    "crv_board_pose_online_quality_anneal": "CRV＋退火＋在线质量评估",
}

DEPTH_PLANE_LABEL = "固定板平面标定（RGB-D）"

# Recorded identifiers used only when displaying previously saved results.
HISTORICAL_CENTER_LABELS = {
    "crv2023": "历史板心法",
    "crv2023_quality": "历史板心法＋质量评分",
    "crv2023_anneal": "历史板心法＋退火",
    "crv2023_quality_anneal": "历史板心法＋质量评分＋退火",
}
