"""Generate the evaluation corpus: four documents of a fictional company, Kestrel Freight GmbH.

The corpus is synthetic on purpose: the golden questions need exact, known answer locations, and
the files must be redistributable. It is built to be hard in realistic ways:

* the same topic appears in several files with different numbers (employee vs contractor leave,
  hotel limits in the handbook vs the travel policy), so retrieval must pick the right source;
* several formats (PDF with pages, DOCX with headings and a table, Markdown);
* facts in tables and lists, not only prose.

Run: ``uv run python scripts/make_corpus.py`` (output is deterministic and committed in eval/corpus).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval/corpus")

HANDBOOK: list[tuple[str, list[str]]] = [
    (
        "Welcome to Kestrel Freight",
        [
            "Kestrel Freight GmbH is a mid-sized logistics company headquartered in Bamberg, Germany, with depots in "
            "Nuremberg, Leipzig and Hamburg. We move palletised freight for manufacturers across Central Europe.",
            "This handbook applies to all permanent employees. Contractors and agency staff are covered by their own "
            "agreements unless a section says otherwise. The handbook is owned by People & Culture and reviewed every "
            "January; the current edition is version 4.2, valid from 1 January 2026.",
            "If anything in this handbook conflicts with your employment contract, the contract takes precedence.",
        ],
    ),
    (
        "Working hours",
        [
            "The standard working week is 38.5 hours for full-time employees. Core hours are 10:00 to 15:00 from "
            "Monday to Thursday and 10:00 to 13:00 on Friday; outside core hours you may plan your time freely.",
            "Overtime must be approved in advance by your line manager. Approved overtime is credited to your "
            "flexitime account, which may hold at most 60 hours. Hours above that limit are paid out with the next "
            "salary run at the normal hourly rate.",
            "Depot staff on shift rotas follow the shift plan published every second Thursday and are not covered by "
            "core hours.",
        ],
    ),
    (
        "Annual leave",
        [
            "Full-time employees receive 28 days of paid annual leave per calendar year. Part-time employees receive a "
            "pro-rata share based on their contracted working days.",
            "Contractors engaged for more than six months receive 20 days of leave, as set out in their contractor "
            "agreement.",
            "Leave requests are submitted in the HR portal at least two weeks in advance. Requests for more than ten "
            "consecutive working days need approval from the department head as well as the line manager.",
            "Up to five unused days may be carried over into the next year. Carried-over days must be taken by "
            "31 March, after which they expire without compensation.",
        ],
    ),
    (
        "Sick leave and parental leave",
        [
            "If you are ill, notify your line manager before 9:00 on the first day of absence. A doctor's certificate "
            "is required from the fourth calendar day of illness; it is transmitted electronically by your doctor.",
            "Employees who become parents may take parental leave of up to three years per child under German law. "
            "Kestrel Freight additionally grants five days of paid special leave on the birth or adoption of a child.",
        ],
    ),
    (
        "Remote work",
        [
            "Office-based employees may work remotely for up to three days per week, agreed with their team. "
            "Remote work from another EU country is allowed for up to 20 working days per calendar year and must be "
            "registered with HR at least five working days beforehand because of social-security rules.",
            "The company provides a laptop and a headset. Employees who work remotely at least two days per week can "
            "claim a one-off home office allowance of 300 euros for a chair or desk.",
        ],
    ),
    (
        "Expenses and benefits",
        [
            "Business expenses are submitted in the expense tool within 30 days, with a photo of the receipt. Expenses "
            "above 250 euros need pre-approval from your line manager.",
            "Every employee receives a Deutschlandticket for local public transport, paid in full by the company. "
            "Employees who prefer cycling can lease a bike through our JobRad partner; the company pays the insurance.",
            "Kestrel Freight contributes 50 percent of the employee's contribution to the company pension plan, up to "
            "a maximum of 100 euros per month.",
        ],
    ),
]

Q3_REPORT: list[tuple[str, list[str], list[list[str]] | None]] = [
    (
        "Q3 2026 at a glance",
        [
            "Revenue for the third quarter of 2026 was 18.4 million euros, up 7 percent on Q3 2025. EBIT was "
            "1.3 million euros, an EBIT margin of 7.1 percent.",
            "Shipment volume grew to 41,200 pallets. On-time delivery was 94.6 percent against a target of 95 percent; "
            "the miss was driven by the closure of the A73 near Nuremberg in August.",
        ],
        None,
    ),
    (
        "Revenue by depot",
        ["Revenue by depot for Q3 2026, in million euros:"],
        [
            ["Depot", "Revenue (m EUR)", "Change vs Q3 2025"],
            ["Bamberg", "6.1", "+4%"],
            ["Nuremberg", "5.2", "+2%"],
            ["Leipzig", "4.0", "+15%"],
            ["Hamburg", "3.1", "+11%"],
        ],
    ),
    (
        "Fleet and sustainability",
        [
            "The fleet had 112 trucks at the end of the quarter. Eight battery-electric trucks entered service in "
            "Leipzig in July, bringing the electric share of the fleet to 14 percent.",
            "Diesel consumption per 100 km fell to 27.9 litres from 29.4 litres a year earlier, mainly thanks to the "
            "driver eco-training programme introduced in March.",
        ],
        None,
    ),
    (
        "Outlook",
        [
            "For the full year 2026 management expects revenue of 72 to 74 million euros. The planned opening of a "
            "fifth depot in Regensburg has been moved from Q4 2026 to Q2 2027 because the building permit is still "
            "pending.",
            "The main risks for Q4 are fuel prices and a shortage of licensed drivers; 9 driver positions are "
            "currently open.",
        ],
        None,
    ),
]

SECURITY: list[tuple[str, list[str]]] = [
    (
        "Purpose and scope",
        [
            "This policy protects Kestrel Freight's information and systems. It applies to employees, contractors and "
            "anyone else with access to company IT, including on personal devices used for work.",
        ],
    ),
    (
        "Passwords and multi-factor authentication",
        [
            "Passwords must be at least 14 characters long. Use the company password manager, Bitwarden, to generate "
            "and store them; never reuse a work password elsewhere.",
            "Multi-factor authentication is mandatory for email, the HR portal, the expense tool and remote access. "
            "Use the authenticator app; SMS codes are only allowed as a fallback.",
            "Passwords are not changed on a schedule. Change a password immediately if you suspect it was exposed.",
        ],
    ),
    (
        "Devices",
        [
            "Company laptops are encrypted with BitLocker and must be locked whenever you leave them unattended. "
            "Screens lock automatically after 5 minutes of inactivity.",
            "Personal phones may be used for email and chat only if enrolled in Intune. Lost or stolen devices must be "
            "reported to the IT service desk within 2 hours so they can be wiped remotely.",
        ],
    ),
    (
        "Reporting security incidents",
        [
            "Report suspected phishing with the Report button in Outlook. Report any other security incident, such as "
            "malware or data sent to the wrong recipient, to security@kestrel-freight.example or by phone on "
            "extension 4400, available around the clock.",
            "Personal data breaches must be assessed by the data protection officer, Dr. Lena Vogt, because the "
            "authority must be notified within 72 hours.",
        ],
    ),
    (
        "Access levels",
        ["Access to systems is granted by role and reviewed every six months:"],
    ),
]

SECURITY_TABLE = [
    ["Role", "Transport management system", "Finance system", "Admin rights on laptop"],
    ["Dispatcher", "Full", "None", "No"],
    ["Driver", "Mobile app only", "None", "No"],
    ["Finance", "Read only", "Full", "No"],
    ["IT", "Full", "Read only", "Yes"],
]

TRAVEL_MD = """# Travel policy

Applies to all business travel by employees of Kestrel Freight GmbH. This policy replaces the travel
rules in the employee handbook where they differ. Version 2.0, valid from 1 March 2026.

## Booking

Book all trips through the travel portal at least seven days before departure where possible.
Trips abroad need approval from the department head.

## Transport

Rail is the default for trips under 600 km. Train travel is booked in second class; first class is
allowed when the journey takes longer than four hours. Domestic flights are not permitted.

Rental cars are allowed only when public transport is not practical. Choose the smallest suitable
category; electric cars are preferred when charging is available at the destination.

Private car use is reimbursed at 0.30 euros per kilometre.

## Hotels

The nightly hotel limit is 130 euros in Germany and 160 euros in Hamburg, Munich and Frankfurt
because of local prices. Abroad, the limit is 180 euros. Breakfast is included in these limits.

## Per diem

Meal allowances follow German tax rules: 14 euros for trips of more than eight hours and 28 euros
for a full day away. If a meal is provided by a customer or hotel, the allowance is reduced.

## After the trip

Submit travel expenses in the expense tool within 30 days. Attach the hotel invoice in the
company's name; credit card slips alone are not accepted.
"""


def make_handbook(path: Path) -> None:
    styles = getSampleStyleSheet()
    story = []
    for i, (heading, paragraphs) in enumerate(HANDBOOK):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(f"Employee Handbook: {heading}", styles["Heading1"]))
        story.extend(Paragraph(p, styles["BodyText"]) for p in paragraphs)
    SimpleDocTemplate(str(path), pagesize=A4, title="Kestrel Freight Employee Handbook", invariant=1).build(story)


def make_report(path: Path) -> None:
    styles = getSampleStyleSheet()
    story = []
    for i, (heading, paragraphs, table) in enumerate(Q3_REPORT):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(heading, styles["Heading1"]))
        story.extend(Paragraph(p, styles["BodyText"]) for p in paragraphs)
        if table:
            story.extend([Spacer(1, 8), Table(table)])
    SimpleDocTemplate(str(path), pagesize=A4, title="Kestrel Freight Q3 2026 Report", invariant=1).build(story)


def make_security(path: Path) -> None:
    doc = Document()
    doc.add_heading("IT Security Policy", level=0)
    for heading, paragraphs in SECURITY:
        doc.add_heading(heading, level=1)
        for p in paragraphs:
            doc.add_paragraph(p)
    table = doc.add_table(rows=len(SECURITY_TABLE), cols=len(SECURITY_TABLE[0]))
    for r, row in enumerate(SECURITY_TABLE):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    fixed = datetime(2026, 3, 1, tzinfo=UTC)  # fixed metadata keeps the file byte-for-byte reproducible
    doc.core_properties.created = doc.core_properties.modified = fixed
    doc.save(str(path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_handbook(OUT / "employee_handbook.pdf")
    make_report(OUT / "q3_2026_report.pdf")
    make_security(OUT / "it_security_policy.docx")
    (OUT / "travel_policy.md").write_text(TRAVEL_MD, encoding="utf-8")
    print(f"corpus written to {OUT}")


if __name__ == "__main__":
    main()
