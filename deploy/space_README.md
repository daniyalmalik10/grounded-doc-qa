---
title: Grounded Doc Q&A
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
short_description: Ask questions about documents and get answers that cite the page
---

# Grounded Doc Q&A: live demo

Upload a PDF, Word or Markdown file and ask questions. Every answer cites the file and page, and
every citation is checked against the source before it is shown.

A sample contract (`sample_service_agreement.pdf`) is preloaded. Try:
- "How long do I have to report hidden damage?"
- "What is the Express price per pallet to Austria?"
- "Do you deliver on Saturdays?"

This demo runs on free tiers: if the daily Gemini quota is used up, answers fall back to quoting the
best-matching sentences. Uploaded files are visible to other visitors and are deleted when the
Space restarts, so don't upload anything private.

Source code, architecture and evaluation: https://github.com/daniyalmalik10/grounded-doc-qa
