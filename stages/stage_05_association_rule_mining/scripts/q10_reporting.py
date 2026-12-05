"""Text and Markdown helpers for the Q10 association-rule view."""

from __future__ import annotations

from pathlib import Path
import argparse

import pandas as pd


def markdown_q10_rule_table(rules: pd.DataFrame, limit: int, *, pairs: bool = False) -> str:
    if rules.empty:
        return "No qualifying rules."
    if pairs:
        lines = [
            "| Foods/drinks | Venue | Itemset | Support | Confidence | Lift | Best single food | Single lift | Incremental lift |",
            "|---|---|---:|---:|---:|---:|---|---:|---:|",
        ]
        for _, row in rules.head(limit).iterrows():
            lines.append(
                f"| {row['food_items']} | {row['venue']} | {int(row['itemset_size'])}-item | "
                f"{row['support']:.3f} | {row['confidence']:.3f} | {row['lift']:.3f} | "
                f"{row['best_single_food']} | {row['best_single_food_lift']:.3f} | "
                f"{row['incremental_lift']:+.3f} |"
            )
        return "\n".join(lines)
    lines = [
        "| Antecedent | Consequent | Itemset | Support | Confidence | Lift |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in rules.head(limit).iterrows():
        lines.append(
            f"| {row['antecedent']} | {row['consequent']} | {int(row['itemset_size'])}-item | "
            f"{row['support']:.3f} | {row['confidence']:.3f} | {row['lift']:.3f} |"
        )
    return "\n".join(lines)


def write_q10_report(
    path: Path,
    *,
    source_rows: int,
    excluded_rows: int,
    min_support_count: int,
    q10_rules: pd.DataFrame,
    q10_reverse_rules: pd.DataFrame,
    q10_sensitivity: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    nonredundant = q10_rules.loc[~q10_rules["is_redundant"]]
    single_rules = nonredundant.loc[nonredundant["food_count"].eq(1)]
    pair_rules = nonredundant.loc[nonredundant["food_count"].eq(2)]
    positive_pairs = pair_rules.loc[pair_rules["incremental_lift"].gt(0.01)]
    flat_pairs = pair_rules.loc[pair_rules["incremental_lift"].abs().le(0.01)]
    top_single = single_rules.sort_values(
        ["lift", "confidence", "support"], ascending=False
    ).head(10)
    top_pairs = pair_rules.sort_values(
        ["incremental_lift", "lift", "confidence"], ascending=[False, False, False]
    ).head(10)
    top_reverse = q10_reverse_rules.sort_values(
        ["lift", "confidence", "support"], ascending=False
    ).head(12)
    selected = q10_sensitivity.loc[q10_sensitivity["selected_threshold"]].iloc[0]

    top_positive = "No food pair exceeded its best single-food rule by more than 0.01 lift."
    low_support_pairs = pair_rules.loc[pair_rules["support"].lt(0.05)]
    caution_text = (
        f"**Small-cell warning:** {len(low_support_pairs)} of {len(pair_rules)} "
        "non-redundant pair rules have support below 0.05 (fewer than 24 respondents). "
        "Their large lift and incremental lift should be treated as exploratory, not stable."
        if len(low_support_pairs)
        else "No non-redundant pair rule has support below 0.05."
    )
    if not positive_pairs.empty:
        row = positive_pairs.sort_values("incremental_lift", ascending=False).iloc[0]
        top_positive = (
            f"The largest incremental lift was **{row['food_items']} => {row['venue']}**: "
            f"support {row['support']:.3f}, confidence {row['confidence']:.3f}, "
            f"lift {row['lift']:.3f}, which was **{row['incremental_lift']:+.3f}** above "
            f"the best single-food rule ({row['best_single_food']}, "
            f"lift {row['best_single_food_lift']:.3f})."
        )

    lines = [
        "# Section 5B: Q10 food/drink combinations and venue",
        "",
        "> **Text and figures only. Synthetic demonstration; no PowerPoint deck was produced.**",
        "",
        "## What this analysis does",
        "",
        "Each respondent becomes one Apriori transaction: Q10 selected food/drink items plus the reported venue.",
        "",
        "| Pattern | Itemset size | Meaning |",
        "|---|---:|---|",
        "| One food/drink + venue | 2-itemset | Does one food/drink co-occur with a venue? |",
        "| Two foods/drinks + venue | 3-itemset | Does a pair add information beyond either food alone? |",
        "",
        "Main direction: food/drink -> venue, including one-food and two-food antecedents.",
        "A reverse descriptive view, venue -> food/drink, is exported separately.",
        "",
        "## Apriori setup",
        "",
        f"- Valid Q10 transactions: **{source_rows}**",
        f"- Excluded Q10 rows: **{excluded_rows}** (outside the required 2-4 item count)",
        "- Apriori maximum itemset size: **3**",
        f"- Minimum support: **{args.min_support:.2f}** = **{min_support_count}** respondents",
        f"- Minimum confidence: **{args.min_confidence:.2f}**",
        f"- Minimum lift: **{args.min_lift:.2f}**",
        "- Redundancy: a longer rule is flagged when a simpler food rule has no lower support, confidence, or lift.",
        "- For 3-item pair rules, incremental lift = pair lift minus the best corresponding single-food lift.",
        "- Positive > 0.01; flat is -0.01 to +0.01; negative < -0.01.",
        "",
        "## Counts at the selected threshold",
        "",
        f"- Frequent itemsets mined: **{int(selected['frequent_itemsets'])}**",
        f"- Qualifying food-to-venue rules: **{int(selected['qualifying_rules'])}**",
        f"- Non-redundant food-to-venue rules: **{int(selected['nonredundant_rules'])}**",
        f"- Non-redundant single-food rules: **{len(single_rules)}**",
        f"- Non-redundant food-pair rules: **{len(pair_rules)}**",
        f"- Pairs with positive incremental lift: **{len(positive_pairs)}**",
        f"- Pairs with flat incremental lift: **{len(flat_pairs)}**",
        "",
        caution_text,
        "",
        "## Single food/drink rules",
        "",
        markdown_q10_rule_table(top_single, 10),
        "",
        "![Q10 food-to-venue rules by lift](q10_food_to_venue_lift.png)",
        "",
        "## Food-pair rules and incremental value",
        "",
        markdown_q10_rule_table(top_pairs, 10, pairs=True),
        "",
        top_positive,
        "",
        "A positive incremental lift means the pair describes the venue better than the strongest",
        "of its two single-food rules. A flat result mainly repeats an existing single-food signal.",
        "",
        "![Incremental lift of food-pair rules](q10_incremental_lift.png)",
        "",
        "## Venue-to-food descriptive rules",
        "",
        "These rules answer which foods are common within a reported venue; they do not replace",
        "the food-to-venue direction.",
        "",
        markdown_q10_rule_table(top_reverse, 12),
        "",
        "## Food/drink profile by venue",
        "",
        "![Food and drink lift within each venue](q10_food_venue_heatmap.png)",
        "",
        "## Threshold sensitivity",
        "",
        "![Q10 threshold sensitivity](q10_threshold_sensitivity.png)",
        "",
        "## Copy-ready interpretation",
        "",
        "> Using L10/L11 Apriori, each synthetic respondent was represented as one transaction",
        "> containing their Q10 food/drink selections and reported venue. Two-item sets examined",
        "> one food/drink plus venue, while three-item sets examined two foods/drinks plus venue.",
        "> Support measures prevalence, confidence measures the venue share among people selecting",
        "> that food combination, and lift compares confidence with the venue baseline. Because",
        "> several three-item rules repeat a strong single-food signal, each pair was also compared",
        "> with the best corresponding single-food rule.",
        "",
        "## Claim boundary",
        "",
        f"1. The analysis uses {source_rows} valid Q10 rows from pilot-seeded synthetic data, not observed Lingnan students.",
        f"2. {excluded_rows} rows outside the required 2-4 item count were excluded from this view.",
        "3. Q10 requires 2-4 selected items, so food co-occurrence is partly built into the questionnaire.",
        f"4. The selected support threshold starts at {min_support_count} synthetic respondents.",
        "5. Lift is descriptive co-occurrence, not causal evidence.",
        "6. A flat-increment pair should not be presented as a new finding.",
        "7. Repeat on a larger real sample before student-facing decisions.",
        "",
        "## Files for manual use",
        "",
        "- q10_food_to_venue_rules.csv",
        "- q10_venue_to_food_rules.csv",
        "- q10_food_venue_itemsets.csv",
        "- q10_2itemsets.csv",
        "- q10_3itemsets.csv",
        "- q10_food_venue_profiles.csv",
        "- q10_itemset_sensitivity.csv",
        "- q10_excluded_rows.csv",
        "- q10_food_to_venue_lift.png",
        "- q10_incremental_lift.png",
        "- q10_food_venue_heatmap.png",
        "- q10_threshold_sensitivity.png",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
