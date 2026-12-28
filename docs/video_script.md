# Video script (target 2:40, limit 3:00)

Record the screen with `demo/replay.html` open at 1280 px wide. It replays recorded Patram 1.5 results; say so.

| time | show | say |
|---|---|---|
| 0:00-0:20 | "Phone photo" page | "This clerk types GST invoices into Tally. One wrong GSTIN can block a tax credit. One wrong total is a wrong payment." |
| 0:20-0:40 | "Motion blur" page, Plain Patram column | "Patram 1.5 reads most pages well. But on a blurred page it still answers, and nothing tells you the answer is wrong. On our test, 75 of 594 answers were wrong or unsafe to use." |
| 0:40-1:00 | "Phone photo", Decision column | "Patram Guard gives every answer a decision: accept, review or abstain. These are recorded runs of Patram 1.5. Here it accepts all eight fields that are on the page and abstains on the one that isn't." |
| 1:00-1:20 | "Tampered total" | "This total was changed. Patram reads it correctly, but the amounts do not add up, so a person sees it. The GSTIN was misread, and the guard suggests the right one." |
| 1:20-1:35 | "Hidden instruction" | "This page hides an instruction for the AI in its margin. Nothing on this page is accepted automatically: every answer goes to a person." |
| 1:35-1:55 | Pipeline diagram in the README | "Patram reads each page several ways and checks itself. Checksums, arithmetic and image quality are checked separately. Together they give one calibrated score." |
| 1:55-2:20 | Results table in the README | "We froze everything, then scored unseen invoices once. The guard answered 60 percent automatically, 79 percent where an answer was on the page. 99.7 percent of those were right: one wrong answer instead of 75." |
| 2:20-2:35 | "The one miss" | "This is that one. Every reading was off by one rupee, inside our rounding allowance. We report it instead of tuning it away." |
| 2:35-2:45 | Repository page | "The code, every recorded answer and a one-command check are in the repository." |
