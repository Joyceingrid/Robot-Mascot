"""
generate_sample_pdf.py — Creates a sample EPF knowledge base PDF.

Run this script once to populate data/documents/ with a realistic
EPF document that the RAG pipeline can index.

Usage:
    python scripts/generate_sample_pdf.py

Requirements:
    pip install reportlab
"""

from __future__ import annotations

from pathlib import Path

try:
    from reportlab.lib.pagesizes  import A4
    from reportlab.lib.styles     import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units      import cm
    from reportlab.lib            import colors
    from reportlab.platypus       import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
    )
except ImportError:
    raise SystemExit(
        "reportlab is not installed.\n"
        "Install it with:  pip install reportlab"
    )


OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "documents" / "epf_information.pdf"


# ─────────────────────────────────────────────────────────────────────────────
# Content
# ─────────────────────────────────────────────────────────────────────────────

SECTIONS = [
    {
        "title": "About EPF École d'Ingénieurs",
        "body": (
            "EPF École d'Ingénieurs is a French private engineering school founded in 1925. "
            "It is accredited by the Commission des Titres d'Ingénieur (CTI) and delivers "
            "the nationally recognized 'Diplôme d'Ingénieur', equivalent to a Master of "
            "Engineering (Bac+5). EPF trains generalist engineers with strong skills in "
            "digital technology, energy, aerospace, and sustainable development."
        ),
    },
    {
        "title": "Campuses",
        "body": (
            "EPF has five campuses across France:\n\n"
            "• Cachan (Île-de-France) — The historical main campus, located near Paris.\n"
            "• Sceaux (Île-de-France) — Second Île-de-France campus.\n"
            "• Troyes (Grand Est) — Campus in the Champagne region.\n"
            "• Montpellier (Occitanie) — Campus in southern France.\n"
            "• Bordeaux (Nouvelle-Aquitaine) — Campus in southwestern France.\n\n"
            "All campuses deliver the same nationally accredited engineering diploma."
        ),
    },
    {
        "title": "Programmes and Curriculum",
        "body": (
            "The engineering programme at EPF lasts 5 years (post-baccalauréat):\n\n"
            "Years 1–2 (Preparatory Cycle): Mathematics, Physics, Computer Science, "
            "Mechanics, and Introduction to Engineering. Classes are held in French.\n\n"
            "Years 3–5 (Engineering Cycle): Students choose a specialisation track:\n"
            "• Digital and Systems Engineering (Numérique & Systèmes)\n"
            "• Energy, Environment and Sustainability (Énergie & Environnement)\n"
            "• Aerospace and Space (Aérospatial)\n"
            "• Embedded Systems and IoT\n"
            "• Data Science and Artificial Intelligence\n\n"
            "The curriculum integrates project-based learning, internships, and "
            "international mobility. Students complete at least 6 months of internship "
            "before graduating. A final-year project (Projet de Fin d'Études, PFE) "
            "is mandatory."
        ),
    },
    {
        "title": "Admission",
        "body": (
            "EPF admits students at several entry levels:\n\n"
            "Post-Baccalauréat (Year 1): Via the Parcoursup national platform. "
            "Candidates with a Baccalauréat général (mathematics + physics recommended) "
            "or a Baccalauréat technologique STI2D/STL are eligible.\n\n"
            "Post-CPGE (Year 3 — Classe Préparatoire aux Grandes Écoles): "
            "Admission via the Banque PT competitive examination. Students from MP, PSI, "
            "PC, and PT preparatory classes are eligible.\n\n"
            "Post-DUT/BTS (Year 3): Students holding a DUT (Diplôme Universitaire de "
            "Technologie), BTS (Brevet de Technicien Supérieur), or a Bachelor's degree "
            "in a relevant scientific field can apply for direct admission to Year 3 "
            "on the basis of academic record and an interview.\n\n"
            "International admissions: International students can apply through the "
            "Campus France portal or directly via EPF's international admissions office. "
            "A B2-level French language certificate is generally required. Please check "
            "the official EPF website (www.epf.fr) for the current calendar and fees."
        ),
    },
    {
        "title": "Tuition Fees",
        "body": (
            "Tuition fees at EPF vary by year of study and student profile. "
            "EPF offers scholarships and financial aid for eligible students. "
            "Students from lower-income families may qualify for a bursary from the "
            "Ministère de l'Enseignement Supérieur (bourse sur critères sociaux).\n\n"
            "Note: Exact tuition figures are updated annually. Always consult the "
            "official EPF admissions office or website (www.epf.fr/admissions) for "
            "the current fee schedule. EPF-Bot will not quote specific figures to "
            "avoid providing outdated information."
        ),
    },
    {
        "title": "Student Life and Associations",
        "body": (
            "EPF has a vibrant student community with more than 40 student clubs and "
            "associations, including:\n\n"
            "• EPF Formula Student — Designs and races a formula-style car.\n"
            "• EPF Robotics — Competes in national robotics competitions (Coupe de France).\n"
            "• BDE (Bureau des Étudiants) — Organises social events, integration weeks.\n"
            "• Junior-EPF — A student-run consultancy offering engineering services.\n"
            "• Sports associations: football, volleyball, climbing, e-sports, and more.\n"
            "• Humanitarian projects in partnership with NGOs.\n\n"
            "Student life facilities include a cafeteria, a sports hall, maker spaces "
            "(FabLabs), computer rooms, and project workshops on each campus."
        ),
    },
    {
        "title": "International Partnerships",
        "body": (
            "EPF has more than 150 partner universities worldwide, allowing students to "
            "complete an exchange semester or academic year abroad. Double-degree "
            "programmes are available with universities in Germany, Spain, Canada, "
            "Mexico, Brazil, and China, among others.\n\n"
            "EPF is a member of the TIME (Top Industrial Managers for Europe) network "
            "and the GRACE network, facilitating European double degrees.\n\n"
            "Erasmus+ agreements cover exchanges within the European Union. "
            "Students typically complete their international mobility in Year 4."
        ),
    },
    {
        "title": "Research and Innovation",
        "body": (
            "EPF hosts several research laboratories and is associated with the "
            "ISAE-Supaéro group in Toulouse. Research areas include:\n\n"
            "• Structural mechanics and materials science.\n"
            "• Renewable energy and smart grids.\n"
            "• Machine learning and computer vision.\n"
            "• Embedded systems and autonomous vehicles.\n"
            "• Environmental engineering.\n\n"
            "Faculty members publish in international peer-reviewed journals and "
            "participate in European research projects (Horizon Europe). Students "
            "can participate in research as part of their final-year projects."
        ),
    },
    {
        "title": "Career Outcomes",
        "body": (
            "EPF graduates work across a wide range of industries. According to the "
            "school's alumni surveys, the most common sectors are:\n\n"
            "• Aerospace and defence (Airbus, Safran, Thales, Dassault Aviation).\n"
            "• Digital technology and software (Capgemini, Sopra Steria, Atos).\n"
            "• Energy (EDF, Engie, TotalEnergies).\n"
            "• Automotive (Stellantis, Renault, Valeo).\n"
            "• Consulting and engineering services.\n\n"
            "The median time to first job after graduation is under 3 months. "
            "Many EPF alumni go on to pursue doctoral studies (PhD) or create their "
            "own startups. The alumni network counts more than 20 000 members worldwide."
        ),
    },
    {
        "title": "Contact and Official Information",
        "body": (
            "Official website:        https://www.epf.fr\n"
            "Admissions:              admissions@epf.fr\n"
            "International office:    international@epf.fr\n\n"
            "Main campus address:\n"
            "EPF École d'Ingénieurs — Campus de Cachan\n"
            "3 bis, rue Lakanal\n"
            "92330 Sceaux, France\n\n"
            "For any official or legal information (fees, dates, regulations), "
            "always refer to the official EPF website or contact the administration "
            "directly. Information in this document is provided for illustrative "
            "purposes and may be outdated."
        ),
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# PDF generation
# ─────────────────────────────────────────────────────────────────────────────

def build_pdf(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=2.5 * cm,
        leftMargin=2.5 * cm,
        topMargin=2.5 * cm,
        bottomMargin=2.5 * cm,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "EPFTitle",
        parent=styles["Title"],
        fontSize=22,
        spaceAfter=6,
        textColor=colors.HexColor("#003087"),   # EPF navy blue
    )
    subtitle_style = ParagraphStyle(
        "EPFSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        textColor=colors.HexColor("#555555"),
        spaceAfter=20,
        alignment=1,  # centre
    )
    heading_style = ParagraphStyle(
        "EPFHeading",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#003087"),
        spaceBefore=14,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "EPFBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=15,
        spaceAfter=8,
    )

    story = []

    # ── Cover block ───────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.5 * cm))
    story.append(Paragraph("EPF École d'Ingénieurs", title_style))
    story.append(Paragraph("Knowledge Base — AI Robot Assistant Project", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#003087")))
    story.append(Spacer(1, 0.5 * cm))

    # ── Sections ──────────────────────────────────────────────────────────────
    for section in SECTIONS:
        story.append(Paragraph(section["title"], heading_style))
        # Replace \n with <br/> for ReportLab
        body_html = section["body"].replace("\n", "<br/>")
        story.append(Paragraph(body_html, body_style))
        story.append(Spacer(1, 0.2 * cm))

    # ── Footer note ───────────────────────────────────────────────────────────
    story.append(Spacer(1, 1 * cm))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    disclaimer = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8,
        textColor=colors.grey,
        spaceBefore=6,
    )
    story.append(Paragraph(
        "This document was generated for the EPF Robot Assistant school project. "
        "For official and up-to-date information, always consult www.epf.fr.",
        disclaimer,
    ))

    doc.build(story)
    print(f"✅  PDF created:  {output_path}")


if __name__ == "__main__":
    build_pdf(OUTPUT_PATH)
