# Answer evaluation

Run 2026-12-10 on 53 questions (45 answerable); embedder `hashing-1024`, reranker `none`, llm `extractive`.

Cases complete: 53/53.

| Metric | Value |
|---|---|
| Answer accuracy (answerable questions) | 0.87 |
| Citation precision | 0.80 |
| Correct refusals (unanswerable questions) | 0.62 |
| False refusals (answerable questions) | 0.07 |
| Faithfulness (LLM judge) | not judged |
| Latency p50 / p95 | 0 ms / 1 ms |
| Tokens in / out (whole run) | 0 / 0 |
| Answered by | extractive: 50, refused before generation: 3 |

| Case | Type | Correct | Answer | Citations |
|---|---|---|---|---|
| hb-01 | factual | ✓ | Employee Handbook: Annual leave Full-time employees receive 28 days of paid annual leave per calendar year. [1] Part-time employees receive a pro-rata share bas | employee_handbook.pdf, p. 3 |
| hb-02 | distractor | ✓ | Contractors engaged for more than six months receive 20 days of leave, as set out in their contractor agreement. [1] Employee Handbook: Annual leave Full-time e | employee_handbook.pdf, p. 3 |
| hb-03 | factual | ✓ | Carried-over days must be taken by 31 March, after which they expire without compensation. [1] Up to five unused days may be carried over into the next year. [1 | employee_handbook.pdf, p. 3 |
| hb-04 | factual | ✓ | Up to five unused days may be carried over into the next year. [1] Carried-over days must be taken by 31 March, after which they expire without compensation. [1 | employee_handbook.pdf, p. 3 |
| hb-05 | factual | ✓ | Employee Handbook: Working hours The standard working week is 38.5 hours for full-time employees. [1] Part-time employees receive a pro-rata share based on thei | employee_handbook.pdf, p. 2; employee_handbook.pdf, p. 3 |
| hb-06 | factual | ✓ | Core hours are 10:00 to 15:00 from Monday to Thursday and 10:00 to 13:00 on Friday; outside core hours you may plan your time freely. [1] Depot staff on shift r | employee_handbook.pdf, p. 2 |
| hb-07 | factual | ✓ | Approved overtime is credited to your flexitime account, which may hold at most 60 hours. [1] | employee_handbook.pdf, p. 2 |
| hb-08 | paraphrase | ✗ | Employee Handbook: Working hours The standard working week is 38.5 hours for full-time employees. [1] | employee_handbook.pdf, p. 2 |
| hb-09 | factual | ✓ | A doctor's certificate is required from the fourth calendar day of illness; it is transmitted electronically by your doctor. [1] | employee_handbook.pdf, p. 4 |
| hb-10 | paraphrase | ✗ | I couldn't find this in the uploaded documents. |  |
| hb-11 | factual | ✓ | Employees who work remotely at least two days per week can claim a one-off home office allowance of 300 euros for a chair or desk. [1] Employee Handbook: Remote | employee_handbook.pdf, p. 5 |
| hb-12 | factual | ✓ | Remote work from another EU country is allowed for up to 20 working days per calendar year and must be registered with HR at least five working days beforehand  | employee_handbook.pdf, p. 5 |
| hb-13 | paraphrase | ✓ | Employees who work remotely at least two days per week can claim a one-off home office allowance of 300 euros for a chair or desk. [1] | employee_handbook.pdf, p. 5 |
| hb-14 | factual | ✓ | Expenses above 250 euros need pre-approval from your line manager. [1] Trips abroad need approval from the department head. [2] | employee_handbook.pdf, p. 6; travel_policy.md, § Booking |
| hb-15 | factual | ✓ | Kestrel Freight contributes 50 percent of the employee's contribution to the company pension plan, up to a maximum of 100 euros per month. [1] | employee_handbook.pdf, p. 6 |
| hb-16 | paraphrase | ✓ | Every employee receives a Deutschlandticket for local public transport, paid in full by the company. [1] Employees who prefer cycling can lease a bike through o | employee_handbook.pdf, p. 6 |
| hb-17 | factual | ✓ | If anything in this handbook conflicts with your employment contract, the contract takes precedence. [1] | employee_handbook.pdf, p. 1 |
| hb-18 | factual | ✓ | This policy protects Kestrel Freight's information and systems. It applies to employees, contractors and anyone else with access to company IT, including on per | it_security_policy.docx, § Purpose and scope; employee_handbook.pdf, p. 1 |
| q3-01 | factual | ✓ | Revenue by depot Revenue by depot for Q3 2026, in million euros: Depot Revenue (m EUR) Change vs Q3 2025 Bamberg 6.1 +4% Nuremberg 5.2 +2% Leipzig 4.0 +15% Hamb | q3_2026_report.pdf, p. 2; q3_2026_report.pdf, p. 1 |
| q3-02 | factual | ✓ | On-time delivery was 94.6 percent against a target of 95 percent; the miss was driven by the closure of the A73 near Nuremberg in August. [1] | q3_2026_report.pdf, p. 1 |
| q3-03 | table | ✓ | Revenue by depot Revenue by depot for Q3 2026, in million euros: Depot Revenue (m EUR) Change vs Q3 2025 Bamberg 6.1 +4% Nuremberg 5.2 +2% Leipzig 4.0 +15% Hamb | q3_2026_report.pdf, p. 2; q3_2026_report.pdf, p. 1 |
| q3-04 | table | ✓ | Revenue by depot Revenue by depot for Q3 2026, in million euros: Depot Revenue (m EUR) Change vs Q3 2025 Bamberg 6.1 +4% Nuremberg 5.2 +2% Leipzig 4.0 +15% Hamb | q3_2026_report.pdf, p. 2; q3_2026_report.pdf, p. 1 |
| q3-05 | factual | ✓ | Fleet and sustainability The fleet had 112 trucks at the end of the quarter. [1] Eight battery-electric trucks entered service in Leipzig in July, bringing the  | q3_2026_report.pdf, p. 3 |
| q3-06 | paraphrase | ✓ | Eight battery-electric trucks entered service in Leipzig in July, bringing the electric share of the fleet to 14 percent. [1] | q3_2026_report.pdf, p. 3 |
| q3-07 | factual | ✓ | Diesel consumption per 100 km fell to 27.9 litres from 29.4 litres a year earlier, mainly thanks to the driver eco-training programme introduced in March. [1] | q3_2026_report.pdf, p. 3 |
| q3-08 | factual | ✓ | The planned opening of a fifth depot in Regensburg has been moved from Q4 2026 to Q2 2027 because the building permit is still pending. [1] The main risks for Q | q3_2026_report.pdf, p. 4 |
| q3-09 | factual | ✓ | Outlook For the full year 2026 management expects revenue of 72 to 74 million euros. [1] Revenue by depot Revenue by depot for Q3 2026, in million euros: Depot  | q3_2026_report.pdf, p. 4; q3_2026_report.pdf, p. 2 |
| q3-10 | paraphrase | ✗ | I couldn't find this in the uploaded documents. |  |
| sec-01 | factual | ✓ | Use the company password manager, Bitwarden, to generate and store them; never reuse a work password elsewhere. [1] Passwords must be at least 14 characters lon | it_security_policy.docx, § Passwords and multi-factor authentication |
| sec-02 | factual | ✓ | Use the company password manager, Bitwarden, to generate and store them; never reuse a work password elsewhere. [1] | it_security_policy.docx, § Passwords and multi-factor authentication |
| sec-03 | paraphrase | ✗ | Change a password immediately if you suspect it was exposed. [1] Access to systems is granted by role and reviewed every six months: Role \| Transport managemen | it_security_policy.docx, § Passwords and multi-factor authentication; it_security_policy.docx, § Access levels |
| sec-04 | factual | ✓ | Lost or stolen devices must be reported to the IT service desk within 2 hours so they can be wiped remotely. [1] Personal data breaches must be assessed by the  | it_security_policy.docx, § Devices; it_security_policy.docx, § Reporting security incidents |
| sec-05 | factual | ✓ | Screens lock automatically after 5 minutes of inactivity. [1] | it_security_policy.docx, § Devices |
| sec-06 | factual | ✓ | Report any other security incident, such as malware or data sent to the wrong recipient, to security@kestrel-freight.example or by phone on extension 4400, avai | it_security_policy.docx, § Reporting security incidents |
| sec-07 | factual | ✓ | Personal data breaches must be assessed by the data protection officer, Dr. Lena Vogt, because the authority must be notified within 72 hours. [1] Report any ot | it_security_policy.docx, § Reporting security incidents |
| sec-08 | table | ✓ | Access to systems is granted by role and reviewed every six months: Role \| Transport management system \| Finance system \| Admin rights on laptop Dispatcher \ | it_security_policy.docx, § Access levels; it_security_policy.docx, § Purpose and scope |
| sec-09 | table | ✓ | Access to systems is granted by role and reviewed every six months: Role \| Transport management system \| Finance system \| Admin rights on laptop Dispatcher \ | it_security_policy.docx, § Access levels |
| tr-01 | factual | ✓ | Train travel is booked in second class; first class is allowed when the journey takes longer than four hours. [1] | travel_policy.md, § Transport |
| tr-02 | distractor | ✓ | The nightly hotel limit is 130 euros in Germany and 160 euros in Hamburg, Munich and Frankfurt because of local prices. [1] | travel_policy.md, § Hotels |
| tr-03 | factual | ✓ | The nightly hotel limit is 130 euros in Germany and 160 euros in Hamburg, Munich and Frankfurt because of local prices. [1] Abroad, the limit is 180 euros. [1] | travel_policy.md, § Hotels |
| tr-04 | factual | ✓ | Private car use is reimbursed at 0.30 euros per kilometre. [1] | travel_policy.md, § Transport |
| tr-05 | paraphrase | ✗ | Revenue by depot Revenue by depot for Q3 2026, in million euros: Depot Revenue (m EUR) Change vs Q3 2025 Bamberg 6.1 +4% Nuremberg 5.2 +2% Leipzig 4.0 +15% Hamb | q3_2026_report.pdf, p. 2; employee_handbook.pdf, p. 1 |
| tr-06 | factual | ✓ | Meal allowances follow German tax rules: 14 euros for trips of more than eight hours and 28 euros for a full day away. [1] If a meal is provided by a customer o | travel_policy.md, § Per diem |
| tr-07 | distractor | ✓ | Submit travel expenses in the expense tool within 30 days. [1] Employee Handbook: Expenses and benefits Business expenses are submitted in the expense tool with | travel_policy.md, § After the trip; employee_handbook.pdf, p. 6 |
| tr-08 | factual | ✗ | I couldn't find this in the uploaded documents. |  |
| un-01 | unanswerable | ✗ | Employee Handbook: Annual leave Full-time employees receive 28 days of paid annual leave per calendar year. [2] Kestrel Freight additionally grants five days of | employee_handbook.pdf, p. 3; employee_handbook.pdf, p. 4 |
| un-02 | unanswerable | ✗ | The planned opening of a fifth depot in Regensburg has been moved from Q4 2026 to Q2 2027 because the building permit is still pending. [1] Outlook For the full | q3_2026_report.pdf, p. 4 |
| un-03 | unanswerable | ✗ | Employee Handbook: Welcome to Kestrel Freight Kestrel Freight GmbH is a mid-sized logistics company headquartered in Bamberg, Germany, with depots in Nuremberg, | employee_handbook.pdf, p. 1; travel_policy.md, § Travel policy |
| un-04 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-05 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-06 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-07 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-08 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
