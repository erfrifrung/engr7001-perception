# Second check of CITATIONS_AUDIT.md (9 Dec 2026, Claude)

Carbon's ledger marks all 14 citations VERIFIED, but some of them point at site home pages instead of the paper. I re-checked the ones that were newest or had weak links against publisher, arXiv or Crossref records. The others are long-established papers whose identifiers match the standard records.

| ID | Result | Fix |
|---|---|---|
| CIT-02 Song et al., *Sensors* 26(12) 3767, 2026 | Exists: MDPI, PubMed and PMC records, published 12 Jun 2026. DOI 10.3390/s26123767. | none |
| CIT-08 Rustler, Volprecht, Hoffmann, IEEE Access 13, 67564–67577 (2025) | Exists. | Add DOI 10.1109/ACCESS.2025.3560810 |
| CIT-10 Piedade et al., SAC-GNC, ICCV 2025 | Exists, pp. 5780–5790. | Replace the bare `openaccess.thecvf.com/` link with DOI 10.1109/ICCV51701.2025.00547 or the CVF paper page |
| CIT-11 Liang et al., G6D, arXiv:2609.23566 | arXiv record exists. | none (it is a preprint; label it as one) |
| CIT-12 Han et al., DS-K3DOM, ICRA 2023 | Exists, pp. 6217–6223. | Replace the bare `ieeexplore.ieee.org/` link with DOI 10.1109/ICRA48891.2023.10160364 (arXiv:2209.07764) |
| CIT-07 engr7001-perception GitHub repo | Not checked: it may be private. | Before printing, confirm it is public or drop the URL. A QR code or link to a private repo is a dead link, and making it public is your decision. |

The three entries Carbon removed (SANDRO, Dengler et al., "Geometric Kalman Filters on Lie Groups") stay removed.
