"""Model size classification and MoE parameter parsing."""

import re


def _cfg():
    import argent.config as cfg
    return cfg


VALID_MODEL_CATEGORIES = ("tiny", "small", "medium", "large", "cloud", "moe")


def get_model_category_override() -> str | None:
    val = _cfg()._get("model_category_override")
    if val and val in VALID_MODEL_CATEGORIES:
        return val
    return None


def set_model_category_override(category: str | None):
    cfg = _cfg()
    config = cfg.load_config()
    if category is None:
        config.pop("model_category_override", None)
    else:
        if category not in VALID_MODEL_CATEGORIES:
            raise ValueError(f"Invalid category '{category}'. Valid: {VALID_MODEL_CATEGORIES}")
        config["model_category_override"] = category
    cfg.save_config(config)


def get_moe_specs(model_name: str) -> tuple[float, float] | None:
    """Extract (total_params_b, active_params_b) from a MoE model name if detectable."""
    if not model_name:
        return None
    name = model_name.lower()

    m = re.search(r'(?:^|[-_:])(?:(\d+(?:\.\d+)?)([bm])?)?[aA](\d+(?:\.\d+)?)([bm])', name)
    if m:
        total_val, total_unit, active_val, active_unit = m.group(1), m.group(2), m.group(3), m.group(4)
        active_b = float(active_val) if active_unit == "b" else float(active_val) / 1000.0
        if total_val:
            total_b = float(total_val) if (total_unit == "b" or not total_unit) else float(total_val) / 1000.0
        else:
            prefix = name[:m.start() + m.group(0).lower().find("a")]
            m_total = re.search(r'(\d+(?:\.\d+)?)([bm])', prefix)
            if m_total:
                t_val, t_unit = m_total.group(1), m_total.group(2)
                total_b = float(t_val) if t_unit == "b" else float(t_val) / 1000.0
            else:
                total_b = active_b * 8.0
        if active_b > 0:
            if total_b < active_b:
                total_b = active_b * 4.0
            return (round(total_b, 1), round(active_b, 2))

    m2 = re.search(r'(\d+)x(\d+(?:\.\d+)?)b', name)
    if m2:
        num_experts = int(m2.group(1))
        expert_size = float(m2.group(2))
        if num_experts >= 2 and expert_size > 0:
            active_b = min(expert_size * 2.0, expert_size * num_experts)
            total_b = expert_size * num_experts
            return (round(total_b, 1), round(active_b, 1))

    is_r1_dense = "deepseek-r1" in name and any(
        k in name
        for k in (
            "distill", ":1.5b", "-1.5b", ":7b", "-7b", ":8b", "-8b",
            ":14b", "-14b", ":32b", "-32b", ":70b", "-70b", "qwen", "llama",
        )
    )
    if not is_r1_dense:
        if (
            re.search(r'\bdeepseek-(?:v3|r1)\b', name)
            or "deepseek-v3" in name
            or ("deepseek-r1" in name and (":671b" in name or name.endswith("deepseek-r1")))
        ):
            return (671.0, 37.0)

    if re.search(r'\bdeepseek-v2(?:\.5)?\b', name) or "deepseek-v2" in name:
        return (16.0, 2.4) if "lite" in name else (236.0, 21.0)
    if "phi-3.5-moe" in name:
        return (42.0, 6.6)
    if "dbrx" in name:
        return (132.0, 36.0)
    if ("snowflake-arctic" in name or re.search(r'\barctic-(?:instruct|base|l|medium)\b', name)) and "embed" not in name:
        return (480.0, 17.0)
    if "jamba" in name:
        return (398.0, 94.0) if "large" in name else (52.0, 12.0)
    if "grok-1" in name:
        return (314.0, 86.0)
    if "olmoe" in name:
        m_ol = re.search(r'olmoe(?:-(\d+(?:\.\d+)?)b-(\d+(?:\.\d+)?)b)?', name)
        if m_ol and m_ol.group(1) and m_ol.group(2):
            return (float(m_ol.group(2)), float(m_ol.group(1)))
        return (7.0, 1.0)
    if "jetmoe" in name:
        m_jet = re.search(r'jetmoe(?:-(\d+(?:\.\d+)?)b)?', name)
        total = float(m_jet.group(1)) if m_jet and m_jet.group(1) else 8.0
        return (total, round(total / 4.0, 1))

    m3 = (
        re.search(r'(?:^|[-_:])moe[-_:]?(?:.*?[-_:])?(\d+(?:\.\d+)?)b', name)
        or re.search(r'(\d+(?:\.\d+)?)b(?:.*?[-_:])?moe\b', name)
    )
    if m3:
        total_b = float(m3.group(1))
        if total_b > 0:
            return (total_b, round(total_b / 4.0, 1))

    return None


def is_moe_model(model_name: str) -> bool:
    if not model_name:
        return False
    if get_moe_specs(model_name) is not None:
        return True
    name = model_name.lower()
    if re.search(r'(?:^|[-_:])moe(?:[-_:]|$)', name):
        if not any(x in name for x in ("embed", "tokenizer", "dataset")):
            return True
    return False


def _classify_by_size(size_b: float) -> str:
    if size_b < 3:
        return "tiny"
    if size_b < 7:
        return "small"
    if size_b < 13:
        return "medium"
    return "large"


def get_model_size_category(model_name: str) -> str:
    """Detect model size category: tiny / small / medium / large / cloud / moe."""
    if not model_name:
        return "medium"

    override = get_model_category_override()
    if override:
        return override

    name = model_name.lower()

    if any(k in name for k in ("glm-", "gpt-", "claude-", "gemini-", "wormsoft", "xkiro")):
        return "cloud"
    if "deepseek" in name and not re.search(r"deepseek-r1", name):
        return "cloud"
    if re.search(r"[:\-_]cloud\b", name):
        return "cloud"

    moe_specs = get_moe_specs(name)
    if moe_specs:
        _, active_b = moe_specs
        return _classify_by_size(active_b)

    for pattern, multiplier in (
        (r':(\d+(?:\.\d+)?)b', 1.0),
        (r'[-_](\d+(?:\.\d+)?)b', 1.0),
        (r':(\d+(?:\.\d+)?)x', 1.0),
    ):
        match = re.search(pattern, name)
        if match:
            return _classify_by_size(float(match.group(1)) * multiplier)

    if any(k in name for k in ("0.5b", "1b", "1.5b", "2b")):
        return "tiny"
    if re.search(r"(?:^|[\s\-_:./])tiny", name):
        return "tiny"
    if re.search(r"(?:^|[\s\-_:./])(mini|nano|micro)(?:$|[\s\-_:./0-9])", name):
        return "tiny"

    return "medium"
