# Corrected v1.1 paper verification

The author supplied the externally compiled final manuscript at [paper/PROJECT2_FULL_MANUSCRIPT_v1_1.pdf](../paper/PROJECT2_FULL_MANUSCRIPT_v1_1.pdf). Local portfolio checks on 15 November 2026 found:

- The Windows PDF API opens the file and reports **33 pages**.
- File size: **762,529 bytes**.
- PDF SHA-256: `aeb1185bc9021134af48b4501c3d8d8304318f0f1204e0b01286b242bf1da9aa`.
- The title/version page identifies Absar Wani and the corrected v1.1 manuscript. Selected stopped-process proof, empirical table, Figure 4 and bibliography pages were rendered and visually inspected. This was a targeted check, not an exhaustive independent review of every rendered equation.
- A fresh source-to-table audit checked **106 numerical cells in nine tables**, with no failed cells, duplicate labels, undefined source references or undefined citation keys. Independent reconstruction from the separately held displayed CSV reproduced all **14** empirical forecast rows; maximum absolute Poisson score discrepancy was approximately `7.3e-12`.
- The corrected LaTeX source remains byte-identical to its entry in the existing v1.1 source-only release. Raw-file SHA-256: `80c81aad771297a733624f14804ca29d9847bd2aa234027a45068986feba7961`. The earlier structural audit hashes LF-normalized source text instead: `f059cb97910c2d6dd3e4178f43e46fd22a47bafdbc9409f4099b7e158b572f8e`.

No local LaTeX rebuild was performed during portfolio preparation: no usable existing compiler was found. The external compiler log and environment were not independently checked. Visual agreement and source checks do not establish a byte-for-byte reproducible external PDF build. Build inputs and commands are documented in [paper/README_V1_1.md](../paper/README_V1_1.md).

The older paper/PROJECT2_FULL_MANUSCRIPT.pdf remains a preserved v1 draft and is excluded from the portfolio index. Stage 04 reports describe the earlier source freeze; their statements that PDF compilation was pending are historical. They are superseded for PDF availability by this verification, without changes to their scientific findings.

The manuscript is **© 2026 Absar Wani, all rights reserved**, outside the [MIT software grant](../LICENSING.md). The paper retains its stated limits: a single market session, exploratory sensitivity on a reused holdout, synthetic market-making assumptions and ordinary floating-point endpoints rather than full outward-rounded numerical certificates.
