"""Generate demo/sample_service_agreement.pdf: a 6-page sample contract to try the app with.

Separate from the evaluation corpus on purpose, so the demo is not tuned to the golden questions.
Run: ``uv run python scripts/make_sample_pdf.py demo/sample_service_agreement.pdf``
"""

import sys
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

S = getSampleStyleSheet()
TS = TableStyle(
    [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]
)


def page(title: str, paras: list[str], table: list[list[str]] | None = None) -> list[Any]:
    out: list[Any] = [Paragraph(title, S["Heading1"])] + [Paragraph(p, S["BodyText"]) for p in paras]
    if table:
        t = Table(table)
        t.setStyle(TS)
        out += [Spacer(1, 8), t]
    return out


pages = [
    page(
        "Kestrel Freight Customer Service Agreement",
        [
            "This Customer Service Agreement (the Agreement) sets out the terms under which Kestrel Freight GmbH, Bamberg, "
            "transports palletised goods for business customers. It applies to all orders placed from 1 January 2027.",
            "The Agreement consists of this document, the price list in Annex A and the order confirmation. If they conflict, "
            "the order confirmation takes precedence, then this Agreement, then the price list.",
            "The Agreement runs for an initial term of 24 months and renews automatically for 12 months at a time unless either "
            "party gives notice at least three months before the end of the current term.",
        ],
    ),
    page(
        "1. Service levels",
        [
            "Kestrel Freight commits to the delivery times below, measured from collection to first delivery attempt. "
            "Times are in working days (Monday to Friday, excluding public holidays in Bavaria)."
        ],
        [
            ["Service", "Delivery time", "Cut-off for same-day collection", "On-time target"],
            ["Standard", "2-3 working days", "14:00", "95%"],
            ["Express", "Next working day", "12:00", "98%"],
            ["Time-definite", "Before 10:00 next day", "11:00", "99%"],
            ["Economy", "4-5 working days", "16:00", "92%"],
        ],
    ),
    page(
        "2. Prices and surcharges",
        [
            "Prices are per pallet and depend on the zone of the delivery address. A fuel surcharge is adjusted on the first day "
            "of each month based on the diesel price index; it is currently 11.5 percent of the freight price.",
            "Pallets heavier than 800 kg or taller than 1.8 m are charged as 1.5 pallet places. Deliveries to private addresses "
            "carry a surcharge of 25 euros per consignment. A tail-lift delivery costs an additional 35 euros.",
        ],
        [
            ["Zone", "Region", "Standard (EUR/pallet)", "Express (EUR/pallet)"],
            ["1", "Bavaria", "68", "95"],
            ["2", "Rest of Germany", "84", "118"],
            ["3", "Austria, Czechia", "112", "158"],
            ["4", "Rest of EU", "149", "on request"],
        ],
    ),
    page(
        "3. Liability and claims",
        [
            "Kestrel Freight is liable for loss of or damage to goods in its care up to 8.33 Special Drawing Rights per kilogram "
            "of gross weight, as provided by section 431 of the German Commercial Code (HGB). Higher limits can be agreed "
            "for a premium of 0.15 percent of the declared value.",
            "Visible damage must be noted on the delivery receipt at the time of delivery. Hidden damage must be reported in "
            "writing within 7 calendar days of delivery. Claims for delay must be made within 21 days.",
            "Claims are submitted through the customer portal with photos, the delivery receipt and the commercial invoice. "
            "Kestrel Freight confirms receipt within 2 working days and aims to settle undisputed claims within 30 days.",
        ],
    ),
    page(
        "4. Dangerous goods and exclusions",
        [
            "Dangerous goods under ADR are accepted only in classes 3, 8 and 9 and in limited quantities, and must be declared "
            "when the order is placed. Undeclared dangerous goods will be returned at the customer's cost.",
            "The following are not accepted: live animals, cash and securities, firearms, and temperature-controlled goods "
            "that need cooling below 15 degrees Celsius.",
        ],
    ),
    page(
        "5. Payment, cancellation and contacts",
        [
            "Invoices are issued weekly and are payable within 14 days without deduction. A 2 percent discount applies to "
            "payment by SEPA direct debit. Late payments incur interest at 9 percentage points above the base rate.",
            "Orders can be cancelled free of charge until 16:00 on the working day before collection. Later cancellations are "
            "charged at 50 percent of the freight price; a failed collection because goods were not ready is charged in full.",
        ],
        [
            ["Topic", "Contact", "Hours"],
            ["Bookings and tracking", "service@kestrel-freight.example, +49 951 000 100", "Mon-Fri 07:00-19:00"],
            ["Claims", "claims@kestrel-freight.example", "Mon-Fri 08:00-16:00"],
            ["Key account manager", "Jonas Weber, +49 951 000 140", "Mon-Fri 09:00-17:00"],
        ],
    ),
]
story = []
for i, p in enumerate(pages):
    if i:
        story.append(PageBreak())
    story += p
SimpleDocTemplate(
    sys.argv[1], pagesize=A4, title="Kestrel Freight Customer Service Agreement (sample)", invariant=1
).build(story)
