# Answer evaluation

Run 2026-12-10 on 53 questions (45 answerable); embedder `gemini/gemini-embedding-001-768`, reranker `none`, llm `gemini`.

Cases complete: 53/53. Run paused (judging stopped: gemini: HTTP 503); re-run to resume.

| Metric | Value |
|---|---|
| Answer accuracy (answerable questions) | 0.98 |
| Citation precision | 1.00 |
| Correct refusals (unanswerable questions) | 1.00 |
| False refusals (answerable questions) | 0.02 |
| Faithfulness (LLM judge) | not judged |
| Latency p50 / p95 | 737 ms / 7801 ms |
| Tokens in / out (whole run) | 37901 / 3223 |
| Answered by | gemini: 50, refused before generation: 3 |

| Case | Type | Correct | Answer | Citations |
|---|---|---|---|---|
| hb-01 | factual | ✓ | Full-time employees receive 28 days of paid annual leave per calendar year [1]. | employee_handbook.pdf, p. 3 |
| hb-02 | distractor | ✓ | Contractors engaged for more than six months receive 20 days of leave, as set out in their contractor agreement [1]. | employee_handbook.pdf, p. 3 |
| hb-03 | factual | ✓ | Carried-over leave days must be taken by 31 March, after which they expire without compensation [1]. | employee_handbook.pdf, p. 3 |
| hb-04 | factual | ✓ | Up to five unused days may be carried over into the next year. [1] | employee_handbook.pdf, p. 3 |
| hb-05 | factual | ✓ | The standard working week for full-time employees is 38.5 hours [1]. | employee_handbook.pdf, p. 2 |
| hb-06 | factual | ✓ | On Fridays, the core hours are from 10:00 to 13:00 [1]. | employee_handbook.pdf, p. 2 |
| hb-07 | factual | ✓ | The flexitime account may hold at most 60 hours [1]. | employee_handbook.pdf, p. 2 |
| hb-08 | paraphrase | ✓ | The flexitime account "may hold at most 60 hours. Hours above that limit are paid out with the next salary run at the normal hourly rate." [1] | employee_handbook.pdf, p. 2 |
| hb-09 | factual | ✓ | A doctor's certificate is required from the fourth calendar day of illness [1]. | employee_handbook.pdf, p. 4 |
| hb-10 | paraphrase | ✓ | Kestrel Freight grants five days of paid special leave on the birth or adoption of a child [1]. | employee_handbook.pdf, p. 4 |
| hb-11 | factual | ✓ | Office-based employees are allowed to "work remotely for up to three days per week" [1]. | employee_handbook.pdf, p. 5 |
| hb-12 | factual | ✓ | Remote work from another EU country is permitted "for up to 20 working days per calendar year" [1]. | employee_handbook.pdf, p. 5 |
| hb-13 | paraphrase | ✓ | Employees who work remotely at least two days per week can claim a one-off home office allowance of 300 euros for a chair or desk [1]. | employee_handbook.pdf, p. 5 |
| hb-14 | factual | ✓ | Expenses that exceed 250 euros require pre-approval from your line manager [1]. | employee_handbook.pdf, p. 6 |
| hb-15 | factual | ✓ | Kestrel Freight contributes 50 percent of the employee's contribution to the company pension plan, up to a maximum of 100 euros per month [1]. | employee_handbook.pdf, p. 6 |
| hb-16 | paraphrase | ✓ | Every employee receives a Deutschlandticket for local public transport, paid in full by the company [1]. | employee_handbook.pdf, p. 6 |
| hb-17 | factual | ✓ | If anything in the handbook conflicts with your employment contract, the employment contract takes precedence [1]. | employee_handbook.pdf, p. 1 |
| hb-18 | factual | ✓ | Kestrel Freight GmbH is headquartered in Bamberg, Germany, with depots located in Nuremberg, Leipzig, and Hamburg [2]. | employee_handbook.pdf, p. 1 |
| q3-01 | factual | ✓ | Revenue for the third quarter of 2026 was 18.4 million euros [2]. | q3_2026_report.pdf, p. 1 |
| q3-02 | factual | ✓ | The on-time delivery rate was 94.6 percent against a target of 95 percent, and the miss was driven by the closure of the A73 near Nuremberg in August [1]. | q3_2026_report.pdf, p. 1 |
| q3-03 | table | ✓ | Leipzig had the highest revenue growth in Q3 2026 with a change of +15%. [1] | q3_2026_report.pdf, p. 2 |
| q3-04 | table | ✓ | The Hamburg depot generated a revenue of 3.1 million euros in Q3 2026 [1]. | q3_2026_report.pdf, p. 2 |
| q3-05 | factual | ✓ | The fleet had 112 trucks at the end of the quarter [1]. | q3_2026_report.pdf, p. 3 |
| q3-06 | paraphrase | ✓ | The electric share of the fleet is 14 percent [1]. | q3_2026_report.pdf, p. 3 |
| q3-07 | factual | ✓ | Diesel consumption per 100 km fell to 27.9 litres from 29.4 litres a year earlier [1]. | q3_2026_report.pdf, p. 3 |
| q3-08 | factual | ✓ | The planned opening of the fifth depot in Regensburg has been moved to Q2 2027 because the building permit is still pending [1]. | q3_2026_report.pdf, p. 4 |
| q3-09 | factual | ✓ | Management expects full-year 2026 revenue of 72 to 74 million euros [1]. | q3_2026_report.pdf, p. 4 |
| q3-10 | paraphrase | ✓ | There are currently 9 driver positions open, which serves as one of the main risks for Q4 due to a shortage of licensed drivers [1]. | q3_2026_report.pdf, p. 4 |
| sec-01 | factual | ✓ | Passwords must have a minimum length of 14 characters [1]. "Passwords must be at least 14 characters long." [1] | it_security_policy.docx, § Passwords and multi-factor authentication |
| sec-02 | factual | ✓ | The company uses Bitwarden as its password manager [1]. | it_security_policy.docx, § Passwords and multi-factor authentication |
| sec-03 | paraphrase | ✓ | No, passwords are not changed on a schedule [1]. "Passwords are not changed on a schedule." [1] | it_security_policy.docx, § Passwords and multi-factor authentication |
| sec-04 | factual | ✓ | Lost or stolen devices must be reported "to the IT service desk within 2 hours so they can be wiped remotely" [1]. | it_security_policy.docx, § Devices |
| sec-05 | factual | ✓ | Screens lock automatically after 5 minutes of inactivity. [1] | it_security_policy.docx, § Devices |
| sec-06 | factual | ✓ | You can report any other security incident, such as malware or data sent to the wrong recipient, by emailing security@kestrel-freight.example or calling extensi | it_security_policy.docx, § Reporting security incidents |
| sec-07 | factual | ✓ | The data protection officer is Dr. Lena Vogt [1]. | it_security_policy.docx, § Reporting security incidents |
| sec-08 | table | ✓ | No, dispatchers do not have access to the finance system as their access level is listed as "None". [1] | it_security_policy.docx, § Access levels |
| sec-09 | table | ✓ | The IT role is the only one that has admin rights on its laptop, as indicated in the access levels table ("IT \| Full \| Read only \| Yes") [1]. | it_security_policy.docx, § Access levels |
| tr-01 | factual | ✓ | Train travel is booked in second class, but first class is permitted when the journey takes longer than four hours [1]. | travel_policy.md, § Transport |
| tr-02 | distractor | ✓ | The nightly hotel limit in Munich is 160 euros [1]. | travel_policy.md, § Hotels |
| tr-03 | factual | ✓ | The nightly hotel limit for trips abroad is 180 euros [1]. | travel_policy.md, § Hotels |
| tr-04 | factual | ✓ | Private car use is reimbursed at 0.30 euros per kilometre [1]. | travel_policy.md, § Transport |
| tr-05 | paraphrase | ✓ | No, you cannot take a domestic flight because "Domestic flights are not permitted." [4] | travel_policy.md, § Transport |
| tr-06 | factual | ✓ | The meal allowance for a full day away is 28 euros [1]. | travel_policy.md, § Per diem |
| tr-07 | distractor | ✗ | I couldn't find this in the uploaded documents. |  |
| tr-08 | factual | ✓ | Book all trips through the travel portal at least seven days before departure where possible [1]. | travel_policy.md, § Booking |
| un-01 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-02 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-03 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-04 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-05 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-06 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-07 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
| un-08 | unanswerable | refused ✓ | I couldn't find this in the uploaded documents. |  |
