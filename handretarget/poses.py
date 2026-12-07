"""Test poses as glove angles (radians), for the human hand model.

The pinch and tripod thumb angles were found with a small search so that, in the
human model, the thumb tip touches the index tip (pinch) or sits between the index
and middle tips (tripod). Angles not listed are 0.
"""

OPEN = {}

FIST = {
    **{f"{f}_mcp_flex": 1.5 for f in ("index", "middle", "ring", "pinky")},
    **{f"{f}_pip_flex": 1.6 for f in ("index", "middle", "ring", "pinky")},
    **{f"{f}_dip_flex": 0.9 for f in ("index", "middle", "ring", "pinky")},
    "thumb_cmc_spread": 0.6, "thumb_cmc_flex": 1.0, "thumb_mcp_flex": 0.6, "thumb_ip_flex": 0.4,
}

PINCH = {
    "index_mcp_flex": 0.7, "index_pip_flex": 0.9, "index_dip_flex": 0.5,
    **{f"{f}_mcp_flex": 0.3 for f in ("middle", "ring", "pinky")},
    **{f"{f}_pip_flex": 0.4 for f in ("middle", "ring", "pinky")},
    "thumb_cmc_spread": 0.13, "thumb_cmc_flex": 0.73, "thumb_mcp_flex": 0.65, "thumb_ip_flex": 0.71,
}

TRIPOD = {
    "index_mcp_spread": 0.12, "index_mcp_flex": 0.7, "index_pip_flex": 0.9, "index_dip_flex": 0.5,
    "middle_mcp_spread": -0.04, "middle_mcp_flex": 0.7, "middle_pip_flex": 0.9, "middle_dip_flex": 0.5,
    **{f"{f}_mcp_flex": 1.2 for f in ("ring", "pinky")},
    **{f"{f}_pip_flex": 1.4 for f in ("ring", "pinky")},
    **{f"{f}_dip_flex": 0.8 for f in ("ring", "pinky")},
    "thumb_cmc_spread": 0.28, "thumb_cmc_flex": 0.79, "thumb_mcp_flex": 0.56, "thumb_ip_flex": 0.60,
}

POSES = {"open": OPEN, "fist": FIST, "pinch": PINCH, "tripod": TRIPOD}


def blend(a, b, t):
    """Angles a fraction t of the way from pose a to pose b (for smooth playback)."""
    names = set(a) | set(b)
    return {n: (1 - t) * a.get(n, 0.0) + t * b.get(n, 0.0) for n in names}
