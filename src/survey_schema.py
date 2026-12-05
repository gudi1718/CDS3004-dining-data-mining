"""Shared schema and label mappings for the Fu Tai dining survey."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class QuestionSpec:
    field: str
    source_index: int
    question_type: str
    required: bool = True
    description: str = ""


QUESTIONS: tuple[QuestionSpec, ...] = (
    QuestionSpec("response_timestamp", 0, "datetime", description="Google Forms response timestamp"),
    QuestionSpec("year_of_study", 1, "categorical", description="Year of study"),
    QuestionSpec("residence", 2, "categorical", description="Current residence arrangement"),
    QuestionSpec("weekly_budget_hkd", 3, "numeric", description="Weekly dining budget near campus (HKD)"),
    QuestionSpec("dining_company", 4, "categorical", description="Typical dining companions"),
    QuestionSpec("main_venue", 5, "categorical", description="Most frequent dining venue in the past two weeks"),
    QuestionSpec("meal_spend_hkd", 6, "numeric", description="Typical spend per lunch or dinner (HKD)"),
    QuestionSpec("meal_periods", 7, "multi_select", description="Usual meal periods"),
    QuestionSpec("walk_queue_tolerance", 8, "ordinal", description="Acceptable walking plus queuing time"),
    QuestionSpec("crowd_transfer", 9, "ordinal", description="Frequency of moving to Fu Tai because campus is crowded"),
    QuestionSpec("order_items", 10, "multi_select", description="Usual food and drink combinations"),
    QuestionSpec("importance_price", 11, "likert", description="Importance of low price and value"),
    QuestionSpec("importance_taste", 12, "likert", description="Importance of taste and food quality"),
    QuestionSpec("importance_convenience", 13, "likert", description="Importance of location convenience"),
    QuestionSpec("importance_speed", 14, "likert", description="Importance of preparation speed and short queues"),
    QuestionSpec("importance_variety", 15, "likert", description="Importance of menu variety"),
    QuestionSpec("importance_ambience", 16, "likert", description="Importance of comfortable dining environment"),
    QuestionSpec("satisfaction_campus", 17, "likert", description="Overall satisfaction with campus dining"),
    QuestionSpec("satisfaction_futai", 18, "likert", description="Overall satisfaction with Fu Tai dining"),
    QuestionSpec("comment", 19, "free_text", required=False, description="Optional suggestion or comment"),
)

EXPECTED_COLUMN_COUNT = len(QUESTIONS)

LIKERT_FIELDS = tuple(q.field for q in QUESTIONS if q.question_type == "likert")
IMPORTANCE_FIELDS = LIKERT_FIELDS[:6]

YEARS = ("Year 1", "Year 2", "Year 3", "Year 4 或以上")
RESIDENCES = (
    "校內宿生（南宿 / 北宿）",
    "校外租屋（屯門區內）",
    "跨區走讀（每日搭車返屋企）",
)
DINING_COMPANIES = (
    "自己一個食為主",
    "2–3 人小圈子一齊食",
    "4 人或以上一大班人食",
)
VENUES = (
    "校內 Student Canteen（良膳 / 學生飯堂）",
    "校內中式茶樓 / 酒樓",
    "富泰邨兩餸飯 / 三餸飯",
    "富泰商場連鎖快餐（麥當勞、KFC、大家樂等）",
    "富泰商場茶餐廳 / 米線 / 其他小店",
)
MEAL_PERIODS = (
    "早餐 (08:00 - 11:00)",
    "午市高峰 (12:00 - 14:00)",
    "下午茶 (14:30 - 17:30)",
    "晚市 (18:00 - 21:00)",
    "宵夜 (21:00 後)",
)
WALK_QUEUE_TOLERANCE = (
    "10 分鐘以內（求快，趕住上堂）",
    "10 - 20 分鐘",
    "20 - 30 分鐘",
    "30 分鐘以上（唔介意等，最緊要好食／坐得舒服）",
)
CROWD_TRANSFER = (
    "從不會（寧願買外賣返 Hall 或等陣先食）",
    "很少會",
    "偶爾會",
    "經常會",
)
ORDER_ITEMS = (
    "碟頭飯 / 燒味飯",
    "兩餸飯 / 三餸飯",
    "湯粉麵 / 米線",
    "漢堡 / 炸雞 / 西式快餐",
    "中式點心 / 小菜（飲茶）",
    "三文治 / 沙律 / 輕食",
    "加配小食（如薯條、雞翼、油菜）",
    "凍飲（加錢轉凍飲 / 汽水 / 咖啡）",
    "熱飲 / 例湯 / 免費水（唔額外加錢買飲品）",
)

VENUE_GROUP_MAP = {
    VENUES[0]: "Campus canteen",
    VENUES[1]: "Campus restaurant",
    VENUES[2]: "Fu Tai rice shop",
    VENUES[3]: "Fu Tai chain fast food",
    VENUES[4]: "Fu Tai cafe / noodle / small shop",
}

VENUE_BINARY_MAP = {
    VENUES[0]: "Campus",
    VENUES[1]: "Campus",
    VENUES[2]: "Fu Tai",
    VENUES[3]: "Fu Tai",
    VENUES[4]: "Fu Tai",
}

WALK_ORDINAL_MAP = {label: score for score, label in enumerate(WALK_QUEUE_TOLERANCE)}
CROWD_ORDINAL_MAP = {label: score for score, label in enumerate(CROWD_TRANSFER)}

MEAL_PERIOD_FLAGS = {
    "meal_breakfast": MEAL_PERIODS[0],
    "meal_lunch_peak": MEAL_PERIODS[1],
    "meal_afternoon_tea": MEAL_PERIODS[2],
    "meal_dinner": MEAL_PERIODS[3],
    "meal_late_night": MEAL_PERIODS[4],
}

ORDER_ITEM_FLAGS = {
    "order_rice_plate": ORDER_ITEMS[0],
    "order_two_or_three_dishes": ORDER_ITEMS[1],
    "order_noodles": ORDER_ITEMS[2],
    "order_western_fast_food": ORDER_ITEMS[3],
    "order_dim_sum": ORDER_ITEMS[4],
    "order_light_food": ORDER_ITEMS[5],
    "order_side_dish": ORDER_ITEMS[6],
    "order_cold_drink": ORDER_ITEMS[7],
    "order_free_or_hot_drink": ORDER_ITEMS[8],
}

OutcomeGroup = Literal["Campus", "Fu Tai", "Unknown"]


def classify_venue(value: str) -> tuple[str, OutcomeGroup]:
    """Map a full venue label to a stable detail group and binary outcome."""

    text = str(value).strip()
    if "校內 Student Canteen" in text:
        return "Campus canteen", "Campus"
    if "校內中式" in text:
        return "Campus restaurant", "Campus"
    if "富泰邨" in text:
        return "Fu Tai rice shop", "Fu Tai"
    if "富泰商場連鎖" in text:
        return "Fu Tai chain fast food", "Fu Tai"
    if "富泰商場" in text:
        return "Fu Tai cafe / noodle / small shop", "Fu Tai"
    return "Unknown venue", "Unknown"


def classify_walk_queue(value: str) -> int | None:
    text = str(value).strip()
    if "10 分鐘以內" in text:
        return 0
    if "10 - 20" in text:
        return 1
    if "20 - 30" in text:
        return 2
    if "30 分鐘以上" in text:
        return 3
    return None


def classify_crowd_transfer(value: str) -> int | None:
    text = str(value).strip()
    if text.startswith("從不會"):
        return 0
    if text == "很少會":
        return 1
    if text == "偶爾會":
        return 2
    if text == "經常會":
        return 3
    return None
