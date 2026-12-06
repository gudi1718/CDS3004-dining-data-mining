"""Build the final CDS3004 PDF report from verified project outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STAGE7 = PROJECT_ROOT / "stages" / "stage_07_final_report_submission"
OUTPUT_PATH = STAGE7 / "outputs" / "CDS3004_Project_Report.pdf"
CONTRIBUTIONS_PATH = STAGE7 / "input" / "contributions.csv"
METADATA_PATH = STAGE7 / "input" / "submission_metadata.json"

SECTION1 = PROJECT_ROOT / "stages" / "stage_01_data_quality_preprocessing" / "outputs" / "pilot_seeded_demo"
SECTION2 = PROJECT_ROOT / "stages" / "stage_02_similarity_distance" / "outputs" / "pilot_seeded_demo"
SECTION3 = PROJECT_ROOT / "stages" / "stage_03_classification_model_evaluation" / "outputs" / "pilot_seeded_demo"
SECTION4 = PROJECT_ROOT / "stages" / "stage_04_clustering" / "outputs" / "pilot_seeded_demo"
SECTION5 = PROJECT_ROOT / "stages" / "stage_05_association_rule_mining" / "outputs" / "pilot_seeded_demo"

NAVY = colors.HexColor("#17324D")
TEAL = colors.HexColor("#0E6F6A")
TEAL_LIGHT = colors.HexColor("#E7F3F1")
BLUE = colors.HexColor("#2B6CB0")
BLUE_LIGHT = colors.HexColor("#EAF2FA")
ORANGE = colors.HexColor("#B75B2A")
ORANGE_LIGHT = colors.HexColor("#FBEFE8")
GREY = colors.HexColor("#5F6B76")
GRID = colors.HexColor("#D7DEE5")
PALE = colors.HexColor("#F6F8FA")
WHITE = colors.white


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_contributions() -> list[list[str]]:
    with CONTRIBUTIONS_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = [
            [
                row.get("member_name_and_id", "").strip(),
                row.get("confirmed_contribution", "").strip(),
                row.get("evidence", "").strip(),
            ]
            for row in reader
            if any((value or "").strip() for value in row.values())
        ]
    return [["Member name / ID", "Confirmed contribution", "Evidence"], *rows]


def contributions_complete(rows: list[list[str]]) -> bool:
    for row in rows[1:]:
        if any("[" in value and "]" in value for value in row):
            return False
    return len(rows) > 1


class ReportDoc(BaseDocTemplate):
    def __init__(self, filename: str, **kwargs):
        super().__init__(filename, **kwargs)
        self.heading_count = 0

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        style_name = flowable.style.name
        if style_name not in {"SectionHeading", "SubHeading"}:
            return
        text = flowable.getPlainText()
        if text == "Contents":
            return
        level = 0 if style_name == "SectionHeading" else 1
        key = f"heading-{self.heading_count}"
        self.heading_count += 1
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=False)


def draw_cover(canvas, doc):
    width, height = A4
    canvas.saveState()
    canvas.setFillColor(PALE)
    canvas.rect(0, 0, width, height, fill=1, stroke=0)
    canvas.setFillColor(NAVY)
    canvas.rect(0, height - 118 * mm, width, 118 * mm, fill=1, stroke=0)
    canvas.setFillColor(TEAL)
    canvas.rect(0, height - 124 * mm, width, 6 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#D6E7E5"))
    canvas.setFillAlpha(0.16)
    canvas.circle(width - 17 * mm, height - 31 * mm, 23 * mm, fill=1, stroke=0)
    canvas.setFillAlpha(1)
    canvas.restoreState()


def draw_page(canvas, doc):
    width, height = A4
    canvas.saveState()
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(22 * mm, 18 * mm, width - 22 * mm, 18 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(22 * mm, 12.5 * mm, "CDS3004 Data Mining - Group Project")
    canvas.drawRightString(width - 22 * mm, 12.5 * mm, f"Page {doc.page}")
    canvas.setFillColor(TEAL)
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.drawString(22 * mm, height - 12.5 * mm, "LINGNAN UNIVERSITY")
    canvas.setFillColor(GREY)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawRightString(width - 22 * mm, height - 12.5 * mm, "5 DECEMBER 2026")
    canvas.restoreState()


def build_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "CoverKicker",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=11,
            textColor=colors.HexColor("#9FD4CF"),
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            "CoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=27,
            leading=33,
            textColor=WHITE,
            alignment=TA_LEFT,
            spaceAfter=9,
        )
    )
    styles.add(
        ParagraphStyle(
            "CoverSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=17,
            textColor=colors.HexColor("#DCE8F2"),
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=19,
            textColor=NAVY,
            spaceBefore=2,
            spaceAfter=10,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            "SubHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.2,
            leading=14,
            textColor=TEAL,
            spaceBefore=8,
            spaceAfter=5,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            "Body",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.7,
            textColor=colors.HexColor("#25313B"),
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            "BodyTight",
            parent=styles["Body"],
            leading=12.6,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            "BulletBody",
            parent=styles["Body"],
            leftIndent=12,
            firstLineIndent=-9,
            bulletIndent=2,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            "Small",
            parent=styles["Body"],
            fontSize=7.9,
            leading=10.4,
            textColor=GREY,
            alignment=TA_LEFT,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            "Caption",
            parent=styles["Small"],
            fontName="Helvetica-Oblique",
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            "TableText",
            parent=styles["Body"],
            fontSize=7.8,
            leading=9.7,
            alignment=TA_LEFT,
            spaceAfter=0,
        )
    )
    styles.add(
        ParagraphStyle(
            "TableHead",
            parent=styles["TableText"],
            fontName="Helvetica-Bold",
            textColor=WHITE,
        )
    )
    styles.add(
        ParagraphStyle(
            "CalloutTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.2,
            leading=11,
            textColor=ORANGE,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            "CalloutBody",
            parent=styles["Body"],
            fontSize=8.8,
            leading=12.1,
            textColor=colors.HexColor("#4A2D20"),
            spaceAfter=0,
        )
    )
    return styles


STYLES = build_styles()


def p(text: str, style: str = "Body") -> Paragraph:
    return Paragraph(text, STYLES[style])


def section(title: str) -> Paragraph:
    return Paragraph(title, STYLES["SectionHeading"])


def subsection(title: str) -> Paragraph:
    return Paragraph(title, STYLES["SubHeading"])


def bullets(items: list[str]) -> list[Paragraph]:
    return [Paragraph(f"- {item}", STYLES["BulletBody"]) for item in items]


def callout(title: str, body: str, color: str = "orange") -> Table:
    fill = ORANGE_LIGHT if color == "orange" else TEAL_LIGHT
    title_style = "CalloutTitle" if color == "orange" else "SubHeading"
    table = Table(
        [[p(title, title_style)], [p(body, "CalloutBody")]],
        colWidths=[174 * mm],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), fill),
                ("BOX", (0, 0), (-1, -1), 0.8, (ORANGE if color == "orange" else TEAL)),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (0, 0), 8),
                ("BOTTOMPADDING", (0, 0), (0, 0), 1),
                ("TOPPADDING", (0, 1), (0, 1), 2),
                ("BOTTOMPADDING", (0, 1), (0, 1), 8),
            ]
        )
    )
    return table


def data_table(rows: list[list[str]], widths: list[float], align_right: set[int] | None = None) -> Table:
    align_right = align_right or set()
    rendered = []
    for row_index, row in enumerate(rows):
        rendered_row = []
        for col_index, value in enumerate(row):
            style_name = "TableHead" if row_index == 0 else "TableText"
            rendered_row.append(Paragraph(str(value), STYLES[style_name]))
        rendered.append(rendered_row)
    table = Table(rendered, colWidths=[width * mm for width in widths], repeatRows=1)
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for row_index in range(1, len(rows)):
        if row_index % 2 == 0:
            commands.append(("BACKGROUND", (0, row_index), (-1, row_index), PALE))
    for col_index in align_right:
        commands.append(("ALIGN", (col_index, 1), (col_index, -1), "RIGHT"))
    table.setStyle(TableStyle(commands))
    return table


def figure(path: Path, max_width_mm: float, max_height_mm: float, caption: str) -> KeepTogether:
    with PILImage.open(path) as image:
        pixel_width, pixel_height = image.size
    ratio = pixel_width / pixel_height
    width = max_width_mm * mm
    height = width / ratio
    if height > max_height_mm * mm:
        height = max_height_mm * mm
        width = height * ratio
    flow_image = Image(str(path), width=width, height=height)
    flow_image.hAlign = "CENTER"
    return KeepTogether([flow_image, p(caption, "Caption")])


def report_story(manifests: dict) -> list:
    cleaning = manifests["cleaning"]
    similarity = manifests["similarity"]
    classification = manifests["classification"]
    clustering = manifests["clustering"]
    association = manifests["association"]

    dt = next(row for row in classification["test_metrics"] if row["model"] == "selected_decision_tree")
    knn = next(row for row in classification["test_metrics"] if row["model"] == "selected_knn")
    svm = next(row for row in classification["test_metrics"] if row["model"] == "selected_svm")
    baseline = next(row for row in classification["test_metrics"] if row["model"] == "dummy_baseline")
    primary = similarity["metrics"]["primary"]
    selected_profiles = [
        row
        for row in clustering["method_comparison"]
        if row["method"] == "K-Means"
    ][0]
    contribution_rows = load_contributions()
    metadata = load_json(METADATA_PATH)
    repository_url = str(metadata.get("public_repository_url", "")).strip()

    story = [
        Spacer(1, 30 * mm),
        p("CDS3004 DATA MINING", "CoverKicker"),
        p("Campus Canteen or Fu Tai?", "CoverTitle"),
        p(
            "An agent-assisted mixed-methods data-mining workflow for exploring "
            "Lingnan students' dining-location choices",
            "CoverSubtitle",
        ),
        Spacer(1, 16 * mm),
        p(
            "<b>Group project report</b><br/>"
            "Data quality | Similarity | Classification | Clustering | Association rules",
            "CoverSubtitle",
        ),
        Spacer(1, 34 * mm),
        Table(
            [
                [
                    p("<b>Data status</b><br/>17 real pilot responses", "Small"),
                    p("<b>Demonstration</b><br/>500 pilot-seeded synthetic cases", "Small"),
                    p("<b>Reproducibility</b><br/>53 automated tests passed", "Small"),
                ]
            ],
            colWidths=[55 * mm, 62 * mm, 55 * mm],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), WHITE),
                    ("BOX", (0, 0), (-1, -1), 0.5, GRID),
                    ("INNERGRID", (0, 0), (-1, -1), 0.35, GRID),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 9),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                    ("TOPPADDING", (0, 0), (-1, -1), 9),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                ]
            ),
        ),
        PageBreak(),
        section("1. Executive summary"),
        p(
            "This report separates the 17 observed pilot responses from the 500 pilot-seeded "
            "simulation cases. All numerical model and rule results below describe the simulation "
            "unless explicitly identified as observed pilot data.",
            "Small",
        ),
        Spacer(1, 2 * mm),
        p(
            "The project asks which factors are associated with Lingnan University students' "
            "choice between eating on campus and eating in Fu Tai Estate. The team built a "
            "reproducible workflow covering the five CDS3004 analytical sections: cleaning, "
            "similarity and distance, classification, clustering, and association-rule mining. "
            "The presentation includes Decision Tree, k-NN, and SVM; K-Means, Ward, and DBSCAN; "
            "and separate context-to-venue, meal/order, and Q10 food-to-venue transaction views.",
        ),
        callout(
            "Critical claim boundary",
            "Only 17 responses are observed. The 500-case dataset is simulated from those pilot "
            "patterns and generator assumptions. Strong synthetic classification, cluster, and "
            "lift values demonstrate that the workflow can recover planted structure; they do not "
            "estimate the preferences of the Lingnan student population and do not establish why "
            "real students choose Fu Tai.",
        ),
        Spacer(1, 4 * mm),
        subsection("What the analysis demonstrates"),
    ]

    story.extend(
        bullets(
            [
                "The cleaning benchmark detected all 95 injected checks and reduced 518 exported "
                "rows to 461 structurally valid analysis rows.",
                "The similarity workflow computed a Gower distance of 0.014722 for the worked "
                "pair R001 and R014 and showed that standardization changes the nearest neighbour.",
                "On the 92-row held-out synthetic test set, Decision Tree reached 93.48% accuracy "
                "and 0.9869 ROC-AUC; k-NN and SVM both reached 100% on all reported metrics.",
                "K-Means with k=3 was the most stable clustering solution (mean ARI 0.999) and "
                "largely agreed with Ward (ARI 0.967).",
                "The context-to-venue view produced 343 qualifying rules, of which 279 were "
                "non-redundant; the Q10 view produced 17 non-redundant food-to-venue rules, "
                "including 13 pairs with positive incremental lift.",
            ]
        )
    )
    story.extend(
        [
            subsection("Bottom line"),
            p(
                "For the real research question, the evidence is insufficient: 17 pilot responses "
                "cannot support stable population estimates, hypothesis tests, or causal claims. "
                "The defensible next step is to collect a larger probability or clearly described "
                "convenience sample, preserve the questionnaire and cleaning rules, and repeat the "
                "same analyses with sample-size diagnostics. The current synthetic results are best "
                "framed as an audited implementation demonstration and a rehearsal of the final "
                "analytical argument.",
            ),
            PageBreak(),
            section("2. Problem, data, and claim boundaries"),
            subsection("2.1 Research question and decision context"),
            p(
                "The target decision is the students' main dining location: Lingnan campus versus "
                "Fu Tai Estate. Potential explanatory groups include affordability, taste, "
                "convenience and walking time, speed and queues, variety, ambience, dining company, "
                "residence, year of study, meal timing, and crowding response. Satisfaction, spend, "
                "ordered food, timestamps, identifiers, and venue labels are treated as outcome-"
                "adjacent information and are excluded from causal-style antecedent sets.",
            ),
            subsection("2.2 Observed data and simulation data"),
        ]
    )

    data_rows = [
        ["Layer", "Count", "Role in project"],
        ["Real pilot responses", "17", "Observed questionnaire responses; questionnaire refinement and synthetic seed patterns"],
        ["Synthetic base cases", "500", "Controlled educational demonstration generated from the 17 pilot patterns"],
        ["Raw synthetic export", "518", "500 base cases plus 18 injected duplicate exports"],
        ["Analysis-ready synthetic rows", "461", "After duplicate removal and structural exclusions"],
        ["Training / test rows", "369 / 92", "Stratified 80/20 split reused in model evaluation"],
    ]
    story.append(data_table(data_rows, [46, 25, 103], align_right={1}))
    story.extend(
        [
            Spacer(1, 3 * mm),
            p(
                "The active synthetic dataset uses random seed 20261115. Its generator deliberately "
                "encodes assumptions linking dining location to price, convenience, taste, variety, "
                "crowding, and order patterns. The classification and association results therefore "
                "measure recoverability of those assumptions, not empirical effect sizes.",
                "Body",
            ),
            subsection("2.3 Ethical and methodological controls"),
        ]
    )
    story.extend(
        bullets(
            [
                "Raw real and raw synthetic files are retained separately and never merged.",
                "Ground-truth and injected-issue files are benchmark metadata, not model inputs.",
                "Feature policies exclude the outcome and post-outcome variables from distance, "
                "clustering, and venue antecedents.",
                "Preprocessing for classification is fitted inside each cross-validation fold; the "
                "test set is evaluated only after model selection.",
                "Cluster labels are descriptive, and post-hoc venue composition is not used in model "
                "selection.",
            ]
        )
    )
    story.extend(
        [
            PageBreak(),
            section("3. Data quality and preprocessing"),
            p(
                "Stage 1 preserved the raw export and applied an explicit, reviewable policy. The "
                "benchmark injected known defects so that detection could be measured rather than "
                "asserted. The workflow identified duplicate answers and timestamps, missing required "
                "fields, invalid numeric and ordinal values, invalid Likert values, category errors, "
                "negative values, zero budgets, spend above budget, and Q10 item-count violations.",
            ),
        ]
    )

    cleaning_rows = [
        ["Check", "Result"],
        ["Raw exported synthetic rows", "518"],
        ["Appended duplicate rows", "18 (all flagged)"],
        ["Structural invalid base cases", "39"],
        ["Retained rows", "461"],
        ["Retained plausible extremes", "14"],
        ["Zero budget changed to missing", "8"],
        ["Injected defect checks", str(cleaning["injected_defect_checks"])],
        ["Detected checks", str(cleaning["detected_defect_checks"])],
        ["Planted-defect recall", f"{cleaning['recall']:.1%}"],
    ]
    story.append(data_table(cleaning_rows, [92, 82], align_right={1}))
    story.extend(
        [
            Spacer(1, 3 * mm),
            p(
                "The policy distinguishes duplicate exports from valid repeated behaviour, invalid "
                "structural records from plausible extremes, and zero budget from an affordable "
                "HK$0 meal. Exclusion is accompanied by a reason; retained anomalies are documented "
                "for sensitivity review. Analysis-ready count is 461, split 140 Campus and 321 Fu Tai.",
            ),
            subsection("Interpretation"),
            p(
                "The 100% recall result is expected because the defects were deliberately injected "
                "and the detector was designed against them. It confirms internal coverage of the "
                "benchmark, not perfect real-world cleaning. The important scientific control is that "
                "the raw source remains unchanged and every removal can be reproduced.",
            ),
            PageBreak(),
            section("4. Similarity and distance"),
            p(
                "The primary mixed-data distance uses 26 profile variables grouped into motivations "
                "(35%), time and price constraints (25%), student context (20%), and dining behaviour "
                "(20%). Gower distance handles the numeric, ordinal, nominal, and binary mix without "
                "forcing all variables onto an artificial common numeric unit. Venue labels are used "
                "only after distance calculation.",
            ),
            subsection("4.1 Worked pair and scaling check"),
        ]
    )

    sim_rows = [
        ["Measure", "Result"],
        ["Query / nearest neighbour", "R001 / R014"],
        ["Neighbour position", "Row 13 (one-based)"],
        ["Gower distance", "0.014722"],
        ["Raw Euclidean numeric distance", "5.099020"],
        ["Standardized Euclidean numeric distance", "1.178288"],
        ["Raw / standardized ratio", "4.3275"],
        ["10-NN same-group rate", f"{primary['knn10_same_group_rate']:.2%}"],
        ["Random same-group probability", f"{primary['random_same_group_probability']:.2%}"],
    ]
    story.append(data_table(sim_rows, [92, 82], align_right={1}))
    story.extend(
        [
            Spacer(1, 3 * mm),
            p(
                "The numeric scaling check changes the nearest neighbour from R390 in raw Euclidean "
                "space to R135 after z-score standardization. Both happen to share the simulated venue "
                "group, but the changed identity is the important methodological lesson: large-unit "
                "variables can dominate an unscaled metric.",
                "Body",
            ),
            figure(
                SECTION2 / "stage2_similarity_overview.png",
                174,
                92,
                "Figure 1. Pairwise distance distribution, neighbour agreement, and scaling comparison. "
                "Simulated data for educational method demonstration.",
            ),
            subsection("4.2 What the similarity result means"),
            p(
                "The simulated profiles are strongly organized by venue group: the 10-nearest-neighbour "
                "same-group rate is 99.89%, compared with 57.71% under random group assignment. Equal-"
                "feature weighting and removing the crowd-transfer variable both preserve positive "
                "between-minus-within separation. This supports the internal consistency of the "
                "simulation, but the separation itself partly reflects generator design and is not "
                "evidence that real Lingnan students form similarly distinct groups.",
            ),
            PageBreak(),
            section("5. Classification and model evaluation"),
            p(
                "The target is a binary venue group: Campus (0) or Fu Tai (1). The modelling set "
                "contains 369 training rows and 92 held-out rows. Numeric, categorical, and binary "
                "predictors are imputed and encoded inside each cross-validation fold. Numeric "
                "features are standardized for k-NN and min-max scaled for SVM. Decision Tree uses "
                "no numeric scaling.",
            ),
            subsection("5.1 Protocol"),
        ]
    )
    story.extend(
        bullets(
            [
                "Stratified 5-fold cross-validation is run on training data only.",
                "Decision Tree compares entropy and Gini criteria across depth 2-8.",
                "k-NN compares k=3, 5, 7, 9, 11, 15, and 21 with Euclidean and Manhattan distance.",
                "SVM compares linear and RBF kernels across regularisation and gamma grids.",
                "Selection uses mean cross-validation accuracy; the test set remains untouched until "
                "the final comparison.",
            ]
        )
    )
    story.extend(
        [
            subsection("5.2 Held-out comparison"),
        ]
    )
    class_rows = [
        ["Model", "Accuracy", "Precision", "Sensitivity", "F1", "ROC-AUC"],
        ["Decision Tree", f"{dt['accuracy']:.4f}", f"{dt['precision']:.4f}", f"{dt['sensitivity']:.4f}", f"{dt['f1_score']:.4f}", f"{dt['roc_auc']:.4f}"],
        ["k-NN", f"{knn['accuracy']:.4f}", f"{knn['precision']:.4f}", f"{knn['sensitivity']:.4f}", f"{knn['f1_score']:.4f}", f"{knn['roc_auc']:.4f}"],
        ["SVM", f"{svm['accuracy']:.4f}", f"{svm['precision']:.4f}", f"{svm['sensitivity']:.4f}", f"{svm['f1_score']:.4f}", f"{svm['roc_auc']:.4f}"],
        ["Majority baseline", f"{baseline['accuracy']:.4f}", f"{baseline['precision']:.4f}", f"{baseline['sensitivity']:.4f}", f"{baseline['f1_score']:.4f}", f"{baseline['roc_auc']:.4f}"],
    ]
    story.append(data_table(class_rows, [43, 25, 25, 28, 24, 28], align_right={1, 2, 3, 4, 5}))
    story.extend(
        [
            Spacer(1, 3 * mm),
            p(
                "The Decision Tree selected entropy with maximum depth 4. Its top synthetic feature "
                "importances are western fast food, dining alone, price importance, speed importance, "
                "dim sum, and walk/queue score. These are properties of the fitted simulated model; "
                "they are not causal estimates and should not be translated into student "
                "recommendations.",
            ),
            figure(
                SECTION3 / "classification_model_comparison.png",
                174,
                82,
                "Figure 2. Held-out synthetic test performance. Positive class is Campus; n=92. "
                "Perfect recovery indicates planted separability, not empirical validity.",
            ),
            callout(
                "Why the near-perfect metrics are not a success claim",
                "The simulation produces strongly separated groups. Perfect k-NN and SVM performance "
                "therefore shows leakage-safe code can recover the generator's structure. A 92-row "
                "synthetic test set cannot establish generalisation to real Lingnan students.",
            ),
            PageBreak(),
            section("6. Clustering"),
            p(
                "Clustering explores descriptive dining-preference and constraint profiles without "
                "using venue choice as an input. The primary input contains 10 features: log weekly "
                "budget, walk/queue tolerance, crowd-transfer behaviour, six importance ratings, and "
                "dining company. Order indicators, satisfaction, spend, identifiers, and venue-derived "
                "fields are excluded.",
            ),
            subsection("6.1 Method comparison"),
        ]
    )
    cluster_rows = [
        ["Method", "Clusters", "Noise", "Silhouette", "Mean ARI"],
        ["K-Means", "3", "0", f"{selected_profiles['silhouette']:.3f}", "0.999"],
        ["Ward", "3", "0", "0.338", "0.946"],
        ["DBSCAN", "3", "12", "0.361", "0.887"],
    ]
    story.append(data_table(cluster_rows, [51, 25, 25, 36, 37], align_right={1, 2, 3, 4}))
    story.extend(
        [
            Spacer(1, 3 * mm),
            p(
                "K-Means and Ward agree strongly (ARI 0.967). DBSCAN finds a similar three-group "
                "structure but labels 12 rows as noise and excludes them from its internal indices. "
                "K-Means was selected because it retains every row, has the highest resampling "
                "stability, and is the most readily interpretable descriptive segmentation here.",
            ),
            figure(
                SECTION4 / "stage4_dashboard.png",
                174,
                103,
                "Figure 3. Clustering model selection, stability, standardized profiles, and post-hoc "
                "venue composition. Simulated data; clusters are descriptive and not causal segments.",
            ),
            PageBreak(),
            section("7. Association-rule mining"),
            p(
                "Apriori is applied to three transaction designs. The context view asks which "
                "pre-outcome factors co-occur with venue. The meal/order view asks which meal periods "
                "and ordered items co-occur without using venue. The Q10 view asks whether one food/"
                "drink or a food/drink pair co-occurs with venue, using 447 rows with the required "
                "2-4 selected Q10 items.",
            ),
            subsection("7.1 Selected thresholds and counts"),
        ]
    )
    rule_rows = [
        ["View", "Transactions", "Qualifying rules", "Non-redundant"],
        ["Context to venue", "461", "343", "279"],
        ["Meal and order", "461", "81", "79"],
        ["Q10 food to venue", "447", "22", "17"],
        ["Q10 venue to food", "447", "4", "Reported separately"],
    ]
    story.append(data_table(rule_rows, [56, 34, 42, 42], align_right={1, 2, 3}))
    story.extend(
        [
            Spacer(1, 3 * mm),
            p(
                "The selected context thresholds are minimum support 0.03 (14 rows), minimum confidence "
                "0.60, and minimum lift 1.10, with itemsets of at most three items. A longer rule is "
                "flagged redundant when its simpler one-item antecedent has no lower support, "
                "confidence, and lift. Threshold sensitivity is reported across support 0.02-0.10 and "
                "confidence 0.60-0.80.",
            ),
            subsection("7.2 Strong illustrative synthetic rules"),
        ]
    )
    top_rule_rows = [
        ["Antecedent", "Consequent", "Support", "Confidence", "Lift"],
        ["budget=low_budget + year=3", "venue=Campus", "0.065", "1.000", "3.293"],
        ["importance_price=low_mid + residence=commuter", "venue=Campus", "0.121", "0.966", "3.179"],
        ["company=alone + year=4_plus", "venue=Fu_Tai", "0.210", "1.000", "1.436"],
        ["budget=medium_budget + year=4_plus", "venue=Fu_Tai", "0.182", "1.000", "1.436"],
    ]
    story.append(data_table(top_rule_rows, [65, 38, 22, 25, 24], align_right={2, 3, 4}))
    story.extend(
        [
            Spacer(1, 3 * mm),
            p(
                "Because the consequence baseline differs sharply (Campus 30.37%; Fu Tai 69.63%), "
                "confidence cannot be compared across outcome classes without lift. A rule can have "
                "high confidence simply because Fu Tai is already common. Support, confidence, lift, "
                "and leverage should be read together, and these values remain descriptive even "
                "within the simulation.",
            ),
            figure(
                SECTION5 / "stage5_dashboard.png",
                174,
                100,
                "Figure 4. Context-rule quality, threshold sensitivity, and meal/order combinations. "
                "Co-occurrence is descriptive and not causal.",
            ),
            PageBreak(),
            section("8. Q10 food/drink combinations"),
            p(
                "The Q10 view examines one-food-plus-venue and two-food-plus-venue itemsets. For each "
                "non-redundant pair rule, incremental lift compares the pair's lift with the best lift "
                "of either constituent single-food rule. This reduces the risk of presenting a pair "
                "as new information when it merely repeats a strong one-item signal.",
            ),
            subsection("8.1 Selected Q10 results"),
        ]
    )
    q10_rows = [
        ["Pattern", "Venue", "Support", "Confidence", "Lift", "Incremental lift"],
        ["light_food + two_or_three_dishes", "Campus", "0.076", "0.850", "2.733", "+1.462"],
        ["free_or_hot_drink + noodles", "Campus", "0.040", "0.783", "2.517", "+1.257"],
        ["free_or_hot_drink + two_or_three_dishes", "Campus", "0.098", "0.603", "1.938", "+0.679"],
        ["free_or_hot_drink + light_food", "Fu_Tai", "0.054", "1.000", "1.451", "+0.568"],
        ["light_food + side_dish", "Fu_Tai", "0.058", "0.963", "1.398", "+0.425"],
    ]
    story.append(data_table(q10_rows, [61, 26, 21, 25, 17, 24], align_right={2, 3, 4, 5}))
    story.extend(
        [
            Spacer(1, 3 * mm),
            p(
                "Among 15 non-redundant pair rules, 13 have positive incremental lift and 2 are flat. "
                "One pair has support below 0.05, so its larger lift should be treated as exploratory. "
                "The Q10 questionnaire constraint itself makes co-occurrence likely, and the simulation "
                "does not resolve direction, causation, or real dietary behaviour.",
            ),
            figure(
                SECTION5 / "q10_incremental_lift.png",
                174,
                96,
                "Figure 5. Incremental lift of Q10 food/drink pairs over each pair's best single-food "
                "rule. Simulated data only.",
            ),
            PageBreak(),
            section("9. Discussion, limitations, and next steps"),
            subsection("9.1 What can be concluded"),
        ]
    )
    story.extend(
        bullets(
            [
                "The team implemented and tested all five required analytical sections with clear "
                "feature policies and reproducible outputs.",
                "The cleaning benchmark and automated tests provide evidence of internal correctness "
                "and reproducibility.",
                "The simulation shows that the chosen methods can recover strong structure, but the "
                "strength of that structure was designed into the generator.",
                "The real 17-response pilot is too small and is not represented as population evidence.",
            ]
        )
    )
    story.append(subsection("9.2 What cannot be concluded"))
    story.extend(
        bullets(
            [
                "The project cannot estimate the proportion of Lingnan students who prefer Campus or Fu Tai.",
                "The synthetic classifiers cannot establish how accurately real students can be classified.",
                "Synthetic feature importance, cluster membership, and association rules cannot be "
                "presented as real student motivations.",
                "No rule or model establishes causality, direction, or a valid policy effect.",
            ]
        )
    )
    story.append(subsection("9.3 Recommended next study"))
    story.append(
        p(
            "Collect a larger real sample with a documented recruitment frame, sample-size plan, "
            "and consent process. Report non-response and missingness, retain the 17 pilot responses "
            "as pilot evidence rather than merging them with new observations, and freeze hypotheses "
            "before evaluating the final dataset. Use the same leakage controls and rule thresholds, "
            "add uncertainty intervals, and consider hierarchical or multinomial methods if dining "
            "location is not genuinely binary.",
        )
    )
    story.extend(
        [
            PageBreak(),
            section("10. Reproducibility and verification"),
            p(
                "The active automated suite passed 53 tests in 1.055 seconds. Tests cover cleaning "
                "accounting, the 95-check defect benchmark, pilot preservation, stratified split and "
                "training-only scaling, worked similarity pairs, scaling sensitivity, classical "
                "classification evaluation, clustering agreement and post-hoc boundaries, Apriori "
                "support correctness, metric definitions, Q10 item-count integrity, incremental lift, "
                "and required outputs.",
            ),
            subsection("10.1 Main commands"),
        ]
    )
    command_rows = [
        ["Purpose", "Command"],
        ["Install dependencies", "python -m pip install -r requirements.txt"],
        ["Run automated tests", "python -m unittest discover -s tests -v"],
        ["Clean the synthetic benchmark", "python stages\\stage_01_data_quality_preprocessing\\scripts\\run_synthetic_cleaning_benchmark.py"],
        ["Rebuild similarity outputs", "python stages\\stage_02_similarity_distance\\scripts\\run_similarity_analysis.py"],
        ["Rebuild classification outputs", "python stages\\stage_03_classification_model_evaluation\\scripts\\run_classification_models.py"],
        ["Rebuild clustering outputs", "python stages\\stage_04_clustering\\scripts\\run_clustering_analysis.py"],
        ["Rebuild association outputs", "python stages\\stage_05_association_rule_mining\\scripts\\run_association_rules.py"],
        ["Rebuild this report", "python stages\\stage_07_final_report_submission\\scripts\\build_project_report.py"],
    ]
    story.append(data_table(command_rows, [57, 117]))
    story.extend(
        [
            Spacer(1, 4 * mm),
            subsection("10.2 Agent-use evidence"),
            p(
                "Ten cleaned Codex trajectories are included with the submission. They preserve "
                "user-visible prompts, assistant messages, and compact tool actions while excluding "
                "hidden reasoning, system/developer instructions, raw tool output, and detected "
                "credential patterns. The trajectories document assistance with code, analysis, "
                "figures, and report preparation. Human review remains necessary for all claims and "
                "team-specific attribution. Six representative original exchanges are also provided "
                "as PNG conversation screenshots.",
            ),
            PageBreak(),
            section("11. Team contributions"),
            callout(
                (
                    "Contribution statement verified"
                    if contributions_complete(contribution_rows)
                    else "Final action required before submission"
                ),
                (
                    "The submitted table contains team-entered names and contributions."
                    if contributions_complete(contribution_rows)
                    else
                    "The workspace does not contain confirmed group-member names, student IDs, or "
                    "the team's agreed allocation of work. Do not invent attribution. Complete "
                    "input/contributions.csv, then regenerate the PDF and submission ZIP."
                ),
            ),
            Spacer(1, 4 * mm),
        ]
    )
    story.append(data_table(contribution_rows, [49, 66, 59]))
    story.extend(
        [
            Spacer(1, 4 * mm),
            p(
                "Workstreams visible from the project history include question design and data audit; "
                "cleaning and preprocessing; similarity and classification; clustering; association "
                "rules and Q10 analysis; presentation production; and final verification. These are "
                "workstreams, not evidence of which person completed each one. The group should also "
                "state who reviewed agent-generated code and who verified each analytical claim.",
            ),
            subsection("AI-use statement"),
            p(
                "OpenAI Codex supported problem decomposition, code drafting, debugging, output "
                "validation, figure preparation, and report drafting. The team selected the research "
                "question and accepts responsibility for the data, method choices, output checks, "
                "and final claims. Synthetic data are labelled throughout; the 17 observed responses "
                "are not statistically expanded into 500 respondents.",
            ),
            PageBreak(),
            section("Appendix A. Submission inventory"),
        ]
    )
    inventory_rows = [
        ["Item", "Location"],
        [
            "Public GitHub repository",
            f'<link href="{repository_url}" color="#2B6CB0">{repository_url}</link>'
            if repository_url
            else "Not configured",
        ],
        ["Submission README with public repository URL", "README.md"],
        ["Project code snapshot", "CDS3004_dining_project/"],
        ["This project report", "CDS3004_Project_Report.pdf"],
        ["Clean agent trajectories and index", "agent_trajectories/"],
        ["Conversation screenshots", "agent_trajectories/screenshots/"],
        ["Contribution statement", "Section 11 of this report and CONTRIBUTIONS.md"],
        ["Submission checklist", "SUBMISSION_CHECKLIST.md"],
    ]
    story.append(data_table(inventory_rows, [74, 100]))
    story.extend(
        [
            Spacer(1, 5 * mm),
            subsection("Appendix B. Key evidence files"),
        ]
    )
    evidence_rows = [
        ["Section", "Primary evidence"],
        ["1. Cleaning", "cleaning_benchmark.md; detected_issues.csv; excluded_records.csv; benchmark_metrics.json"],
        ["2. Similarity", "worked_pair_summary.json; raw_vs_standardized_distance.csv; label_separation_metrics.csv"],
        ["3. Classification", "modeling_manifest.json; classification_model_comparison.csv; confusion matrices"],
        ["4. Clustering", "clustering_manifest.json; cluster_profiles.csv; method agreement and figures"],
        ["5. Association", "association_manifest.json; rule tables; threshold sensitivity; Q10 exports"],
    ]
    story.append(data_table(evidence_rows, [38, 136]))
    story.extend(
        [
            Spacer(1, 6 * mm),
            p(
                "Report generated from verified local artifacts on 5 December 2026. All metrics in "
                "Sections 4-8 are for the pilot-seeded synthetic demonstration unless explicitly "
                "identified as observed pilot data.",
                "Small",
            ),
        ]
    )
    return story


def main() -> None:
    manifests = {
        "cleaning": load_json(SECTION1 / "benchmark_metrics.json"),
        "similarity": load_json(SECTION2 / "run_manifest.json"),
        "classification": load_json(SECTION3 / "classification_manifest.json"),
        "clustering": load_json(SECTION4 / "clustering_manifest.json"),
        "association": load_json(SECTION5 / "association_manifest.json"),
    }
    if not all(manifests[key].get("synthetic", True) for key in manifests if key != "cleaning"):
        raise ValueError("A section manifest is not marked synthetic; adjust the report claim boundary.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = ReportDoc(
        str(OUTPUT_PATH),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=22 * mm,
        title="CDS3004 Campus Canteen or Fu Tai - Group Project Report",
        author="CDS3004 Group Project",
        subject="Agent-assisted data-mining project report",
    )
    cover_frame = Frame(
        20 * mm,
        18 * mm,
        A4[0] - 40 * mm,
        A4[1] - 36 * mm,
        id="cover-frame",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    body_frame = Frame(
        18 * mm,
        22 * mm,
        A4[0] - 36 * mm,
        A4[1] - 43 * mm,
        id="body-frame",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates(
        [
            PageTemplate(id="cover", frames=[cover_frame], onPage=draw_cover),
            PageTemplate(id="body", frames=[body_frame], onPage=draw_page),
        ]
    )

    story = report_story(manifests)
    story.insert(0, Paragraph("", STYLES["Body"]))
    story.insert(0, Spacer(1, 0))
    from reportlab.platypus import NextPageTemplate

    story.insert(0, NextPageTemplate("body"))

    doc.build(story)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
