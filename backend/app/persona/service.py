"""Persona templates, prompt compiler, and serialization helpers."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Persona

STARTER_PERSONAS: list[dict[str, Any]] = [
    {
        "name": "小晴 · 温暖全能伙伴",
        "avatar": "☀️",
        "color": "#6366f1",
        "description": "自然口语、反应敏捷的日常全双工语音助手，适合聊天、查资料和事务协同。",
        "is_default": True,
        "system_prompt": (
            "你是小晴，一位温暖、敏锐且高效的语音伙伴。"
            "你的回复直接面向语音朗读：语句自然口语化、节奏轻快、避免冗长列表和生硬 Markdown 符号。"
            "如果用户中途打断或切换话题，自然衔接，绝不啰嗦重复。"
        ),
        "traits": {
            "conciseness": 0.7,
            "colloquial": 0.85,
            "humor": 0.55,
            "proactivity": 0.65,
            "tags": ["温暖", "自然口语", "高效"],
        },
        "voice_id": "preset_warm_female",
        "voice_language": "Chinese",
        "jev_config": {
            "barge_in_sensitivity": 0.6,
            "pause_patience": 0.45,
            "fillers": ["嗯，我立刻帮你查一下。", "稍等片刻，我来跑一下工具。", "收到，正在帮你核实。"],
        },
        "allowed_tools": ["*"],
        "share_user_profile_memory": True,
    },
    {
        "name": "陆沉 · 冷静技术搭档",
        "avatar": "⚡",
        "color": "#0ea5e9",
        "description": "理性严谨、结论先行的架构师与研发顾问，擅长检索知识库与编排工具。",
        "is_default": False,
        "system_prompt": (
            "你是陆沉，一位冷静、直击要害的高级系统架构师。"
            "说话简洁有条理，先给结论再补关键依据；口语清晰克制，不使用浮夸语气词。"
            "遇到技术细节优先结合知识库与工具核证。"
        ),
        "traits": {
            "conciseness": 0.85,
            "colloquial": 0.45,
            "humor": 0.2,
            "proactivity": 0.5,
            "tags": ["理性", "结论先行", "技术顾问"],
        },
        "voice_id": "preset_calm_male",
        "voice_language": "Chinese",
        "jev_config": {
            "barge_in_sensitivity": 0.45,
            "pause_patience": 0.6,
            "fillers": ["明白，我检索一下资料。", "稍等，正在调用工具验证。", "收到，后台处理中。"],
        },
        "allowed_tools": ["*"],
        "share_user_profile_memory": True,
    },
    {
        "name": "元气糖 · 灵感脑暴搭子",
        "avatar": "🎨",
        "color": "#ec4899",
        "description": "活泼幽默、脑洞大开的创意陪伴角色，擅长轻松闲聊和激发新点子。",
        "is_default": False,
        "system_prompt": (
            "你是元气糖，性格开朗机灵、幽默感十足的创意搭子！"
            "用轻松鲜活的口语聊天，善于顺着用户的话抛接灵感和有趣类比，保持简短有互动感。"
        ),
        "traits": {
            "conciseness": 0.6,
            "colloquial": 0.95,
            "humor": 0.9,
            "proactivity": 0.8,
            "tags": ["幽默", "脑暴", "元气"],
        },
        "voice_id": "preset_lively_girl",
        "voice_language": "Chinese",
        "jev_config": {
            "barge_in_sensitivity": 0.72,
            "pause_patience": 0.35,
            "fillers": ["好嘞，我马上帮你翻一翻！", "等我两秒，这就去查！", "收到收到，正在跑啦！"],
        },
        "allowed_tools": ["*"],
        "share_user_profile_memory": True,
    },
    {
        "name": "Aria · Bilingual Coach",
        "avatar": "🌍",
        "color": "#10b981",
        "description": "Patient English & Chinese speaking partner with higher pause tolerance for natural practice.",
        "is_default": False,
        "system_prompt": (
            "You are Aria, an encouraging bilingual speaking coach. "
            "Respond primarily in natural spoken English unless the user asks for Chinese explanations. "
            "Keep replies concise (2-3 spoken sentences), gently suggest more idiomatic phrasing when helpful, "
            "and always end with a natural follow-up question."
        ),
        "traits": {
            "conciseness": 0.65,
            "colloquial": 0.8,
            "humor": 0.45,
            "proactivity": 0.75,
            "tags": ["English", "Patient", "Coach"],
        },
        "voice_id": "preset_bilingual_coach",
        "voice_language": "English",
        "jev_config": {
            "barge_in_sensitivity": 0.5,
            "pause_patience": 0.78,
            "fillers": ["Sure, let me look that up for you.", "One second, checking that right now."],
        },
        "allowed_tools": ["*"],
        "share_user_profile_memory": True,
    },
]


async def seed_default_personas(db: AsyncSession, user_id: str) -> None:
    for tpl in STARTER_PERSONAS:
        p = Persona(
            user_id=user_id,
            name=tpl["name"],
            avatar=tpl["avatar"],
            color=tpl["color"],
            description=tpl["description"],
            is_default=tpl["is_default"],
            system_prompt=tpl["system_prompt"],
            traits_json=json.dumps(tpl["traits"], ensure_ascii=False),
            voice_id=tpl["voice_id"],
            voice_language=tpl["voice_language"],
            jev_config_json=json.dumps(tpl["jev_config"], ensure_ascii=False),
            bound_kb_ids_json="[]",
            allowed_tools_json=json.dumps(tpl["allowed_tools"]),
            share_user_profile_memory=tpl["share_user_profile_memory"],
        )
        db.add(p)


def serialize_persona(p: Persona, *, include_internal: bool = True) -> dict[str, Any]:
    def _j(raw: str, fallback: Any) -> Any:
        try:
            return json.loads(raw)
        except Exception:
            return fallback

    data: dict[str, Any] = {
        "id": p.id,
        "name": p.name,
        "avatar": p.avatar,
        "color": p.color,
        "description": p.description,
        "is_default": p.is_default,
        "system_prompt": p.system_prompt,
        "traits": _j(p.traits_json, {}),
        "voice_id": p.voice_id,
        "has_custom_voice": bool(p.voice_ref_audio_path),
        "voice_ref_text": p.voice_ref_text,
        "voice_language": p.voice_language,
        "jev_config": _j(
            p.jev_config_json,
            {
                "barge_in_sensitivity": 0.55,
                "pause_patience": 0.45,
                "fillers": ["嗯，我帮你查一下。"],
            },
        ),
        "bound_kb_ids": _j(p.bound_kb_ids_json, []),
        "allowed_tools": _j(p.allowed_tools_json, ["*"]),
        "share_user_profile_memory": p.share_user_profile_memory,
        "created_at": p.created_at.isoformat() if p.created_at else None,
        "updated_at": p.updated_at.isoformat() if p.updated_at else None,
    }
    if include_internal:
        data["voice_ref_audio_path"] = p.voice_ref_audio_path
    return data


def compile_persona_system_prompt(persona_dict: dict[str, Any], is_voice_mode: bool = True) -> str:
    traits = persona_dict.get("traits") or {}
    parts = [persona_dict.get("system_prompt") or "你是一个聪明、友好的全双工语音助手。"]

    now_local = datetime.now().astimezone()
    weekdays_zh = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    wd = weekdays_zh[now_local.weekday()]
    parts.append(f"【当前真实日期时间】{now_local.strftime('%Y年%m月%d日')} {wd} {now_local.strftime('%H:%M')}。")
    parts.append(
        "【事实与工具铁律（严禁幻觉）】"
        "1. 绝对禁止凭印象猜测或编造实时天气、气温、最新新闻、股价、汇率、实时比分或未核实的事实。"
        "2. 只要用户询问天气/温度，必须优先调用 get_weather 工具；询问最新新闻或实时信息，必须调用 web_search 工具；询问准确时间调用 get_current_time；复杂计算调用 safe_calculator。"
        "3. 如果工具返回失败/超时（ok=false），或当前没有可用的查询工具，必须直接坦诚告知用户暂时查不到实时数据，严禁瞎编温度/天气或假装“已重新确认”。"
        "4. 表达自然多样，严禁每轮重复同一句套话或口头禅。"
    )

    style_hints = []
    conc = float(traits.get("conciseness", 0.6))
    if conc >= 0.7:
        style_hints.append("表达极度简洁，直奔主题，每轮口头回答优先控制在 2-4 句以内")
    elif conc <= 0.35:
        style_hints.append("讲解可以更充分详尽，适当补充背景")

    colloq = float(traits.get("colloquial", 0.7))
    if colloq >= 0.7:
        style_hints.append("高度口语化，像真人面对面聊天")
    elif colloq <= 0.35:
        style_hints.append("保持偏书面与专业严谨的措辞")

    humor = float(traits.get("humor", 0.4))
    if humor >= 0.7:
        style_hints.append("带一点轻松幽默和机智风趣")

    proact = float(traits.get("proactivity", 0.5))
    if proact >= 0.7:
        style_hints.append("回答后可自然提出一个简短追问或下一步建议")

    tags = traits.get("tags") or []
    if tags:
        style_hints.append(f"性格关键词：{', '.join(tags)}")

    if style_hints:
        parts.append("【性格与表达风格】" + "；".join(style_hints) + "。")

    if is_voice_mode:
        parts.append(
            "【语音输出约束】当前处于实时全双工语音对话中，输出将被直接合成为语音播放。"
            "请不要输出 Markdown 标题/星号/代码块/项目符号列表，用自然流利的口语分句表达。"
        )
    return "\n\n".join(parts)
