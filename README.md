# Kaggle competitions

This repo tracks the Kaggle competitions we have submitted to under the account `fanbyprinciple`: what we submitted, how it scored, and the code behind it.

## Status

<!-- tracker:start -->
_Last refreshed 2026-12-28 with `update_tracker.py`._

| Competition | Subs | Best public | Rank | Last submission | Notebooks |
|---|---|---|---|---|---|
| [OFC 2027 fibre-optic vehicle detection](https://www.kaggle.com/competitions/ofc-2027-ml-challenge-fibre-optic-vehicle-detection) | 2 | 0.31110 | 74 / 184 | 2026-12-24 | [ofc-2027-das-that-remembers-the-last-platoon](https://www.kaggle.com/code/fanbyprinciple/ofc-2027-das-that-remembers-the-last-platoon) |
| [Playground S6E12](https://www.kaggle.com/competitions/playground-series-s6e12) | 2 | 0.84471 | 181 / 3121 | 2026-12-24 | [s6e12-six-ways-to-blend-scored-out-of-fold](https://www.kaggle.com/code/fanbyprinciple/s6e12-six-ways-to-blend-scored-out-of-fold), [s6e12-narwhal-super-blend-fork](https://www.kaggle.com/code/fanbyprinciple/s6e12-narwhal-super-blend-fork), [s6e12-part4-oof-gentf-bag-fork](https://www.kaggle.com/code/fanbyprinciple/s6e12-part4-oof-gentf-bag-fork), [s6e12-six-ways-blend-fork](https://www.kaggle.com/code/fanbyprinciple/s6e12-six-ways-blend-fork) |
| [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) | 2 | 0.765 | 2430 / 11858 | 2026-12-24 | [name-that-llm-bi-cluster-fork](https://www.kaggle.com/code/fanbyprinciple/name-that-llm-bi-cluster-fork) |
| [Santa 2026](https://www.kaggle.com/competitions/santa-2026) | 1 | 124132 | 2589 / 7879 | 2026-12-23 | - |
| [Novartis breast cancer](https://www.kaggle.com/competitions/novartis-breastcancer) | 2 | 0.71 | 964 / 4461 | 2026-12-23 | [novartis-bc-v15-survival-ensemble-offline](https://www.kaggle.com/code/fanbyprinciple/novartis-bc-v15-survival-ensemble-offline), [novartis-bc-pfs-rank-blend-leak-free](https://www.kaggle.com/code/fanbyprinciple/novartis-bc-pfs-rank-blend-leak-free) |
| [PTCG AI battle (simulation)](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground) | 2 | 842.1 | 428 / 1217 | 2026-12-23 | [ptcg-does-deeper-pimc-search-pay-off](https://www.kaggle.com/code/fanbyprinciple/ptcg-does-deeper-pimc-search-pay-off), [ptcg-unified-pimc-agent-fork](https://www.kaggle.com/code/fanbyprinciple/ptcg-unified-pimc-agent-fork) |
<!-- tracker:end -->

Ranks come from the public leaderboard. Public notebooks: OFC 2027, S6E12 out-of-fold blend comparison, PTCG deeper-PIMC A/B, both Novartis notebooks and the Name That LLM time-guard fork. The others are unchanged forks of public work, kept private; their links work only for the account owner. Final standings use the private leaderboard, which can differ a lot, especially in small-test competitions such as OFC.

## Writeup competitions (entered, judged on a Kaggle Writeup)

These have no leaderboard score, so `update_tracker.py` doesn't cover them. Checked 2026-12-28 from each competition's rules pages.

| Competition | Deadline (UTC) | Deliverable | Judging | Status |
|---|---|---|---|---|
| [Physical Engineering's Last Exam](https://www.kaggle.com/competitions/physical-engineerings-last-exam) ($400k) | **2027-01-05** | Writeup ≤2,000 words with the commit SHA at the top; 3 figures (architecture, score-vs-cost, dev failure breakdown); public Apache/MIT GitHub agent harness (`submission.yaml`, `serve.py`, `harness.py`, passes `kit check`) | Stage 1 rubric (insight 25, engineering reasoning 25, cross-model 15, efficiency 20, clarity 15), top 100 → Stage 2 on 56 hidden tasks | not started |
| [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) ($100k) | **2027-01-06** | Writeup ≤2,000 words, <10 figures/tables, public notebook; must link Combine tracking to game performance | Football 30, data science 30, writeup 20, visualisation 20 | **submitted 2026-12-29** (Open Track): [writeup source](nfl-bdb-2027/submission/writeup.md), [notebook](https://www.kaggle.com/code/fanbyprinciple/seventy-five-snaps-rookie-ol) |
| [GovTech Match AI hackathon](https://www.kaggle.com/competitions/gov-tech-match-ai-hackaton) (kudos) | 2027-01-31 | Writeup ≤1,500 words (EN/ES), public Run-All notebook agent (open models on Kaggle, web search without API keys), ≤5 min YouTube video, cover image | Effectiveness 30, reliability 25, technical 20, UX 15, impact 10 | not started |
| [Soccer feature design hackathon](https://www.kaggle.com/competitions/soccer-feature-design-hackathon) ($10k) | 2027-02-17 | Writeup from the template plus a **private** notebook shared only with the host, writing `features.csv` (25–50 raw-aggregate features, ≥15 Opta/Wyscout pairs) | Concept 30, methodology 40, execution 30 | not started; **must not be open-sourced before results** |
| [PetFinder AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) ($50k) | 2027-02-28 | Writeup ≤1,500 words, ≤3 min video, public notebook, **live deployed system** kept online through judging, GitHub repo | Data science 30, impact 30, UX 20, cost 10, writeup 10 | not started |

These score on a CSV but require a report if we reach the top:

- **OFC 2027:** finalists (announced 2027-02-15) submit code, frozen models and a short method report. It must give the per-instrument APs, the fusion gain ΔAP = AP_fusion − max(AP_PM1000, AP_coherent), and how Day 2 data was used.
- **Territorial convergence** (deadline 2027-03-31): a top 10 finish requires a public OSI-licensed notebook and a methodology post in Discussion by 2027-04-14.

No writeup needed:

- **FlagOS season 2** (2026-12-30): the umbrella page only. Submission rules live on the separate track-1 and track-2 competitions and require registering on the FlagOS site, so it is too late to start.
- **5-day AI evaluation course:** a course, not a contest.

## Notes per competition

<details open><summary><b>OFC 2027 fibre-optic vehicle detection</b> (<code>ofc2027/</code>)</summary>

- **Task:** detect vehicles crossing a bridge from DAS, PM1000 and coherent-receiver data. The score is the mean AP over four columns, and models must be causal.
- **Base:** [dxeeeee / Local DAS and Stokes Templates](https://www.kaggle.com/code/dxeeeee/ofc-2027-local-das-and-stokes-templates), credited in our notebook.
- **Our change:** a DAS "traffic-cycle memory". It asks whether the bridge band was loud about one light cycle (~96 s) ago, using only DAS data from `[t-120 s, t]` of the same recording.
- **Local CV, p_das:** Fixed 0.304 → 0.344 and Rolling 0.265 → 0.343. Of the blocked folds, one gains, one loses and one is flat.
- **Public LB:** v1 0.28752, then v2 0.31110, which beats the original's 0.28493. Only about 9 positives are scored on public, so treat this as noise.
- **Final selection:** select **v2**. v1 looked back about 160 s, which breaks the host's 120 s history clarification.
- **Files:**
  - `mine/`: the published notebook and its kernel metadata.
  - `work/`: experiment scripts. `harness.py` holds the CV protocols, and `exp*.py` are the ablations.

</details>

<details><summary><b>Playground S6E12</b> (<code>s6e12-oof-blend/</code>)</summary>

- **Public notebook:** [Six ways to blend, scored out-of-fold](https://www.kaggle.com/code/fanbyprinciple/s6e12-six-ways-to-blend-scored-out-of-fold). It scores the six blend operations from "Six Ways to Blend" with nested CV on Part 4's 265 OOF members.
- **Finding:** the 265-member logistic stack beats every operation in all 5 folds, by 30–90 ×1e-5 AUC. Unweighted means get worse as members are added, and the clipped residual is the worst.
- **Public LB:** 0.83883 for the CV-only stack. The best public, 0.84471, is a NARWHAL fork tuned on public-LB feedback.
- **Final selection:** pick both, one robust and one LB-tuned. Deadline 2026-12-31.

</details>

<details><summary><b>Name That LLM</b> (<code>fork_ntl*</code>)</summary>

- Bi-cluster fork with an 8h20 runtime guard (code competition).
- **Public LB:** 0.765. The fork adds only a runtime guard; the original scores 0.766.

</details>

<details><summary><b>Santa 2026</b> (<code>santa-2026/</code>)</summary>

- `merge.py` merges the best public solutions and `validate.py` checks them locally.
- **Best public:** 124132 (lower is better).

</details>

<details><summary><b>PTCG battle</b></summary>

- **Public notebook:** [Does deeper PIMC search pay off?](https://www.kaggle.com/code/fanbyprinciple/ptcg-does-deeper-pimc-search-pay-off). It is a seat-swapped A/B test of 6/4 determinizations over the top 4 moves, against 3/2 over the top 3.
- **Result:** no gain. Head-to-head 0.505 over 200 BO3 matches (95% CI [0.436, 0.574]); against the fixed panel 0.956 vs 0.978. The original agent is kept.

</details>

<details><summary><b>Novartis breast cancer / PTCG ladder entries</b></summary>

- This work lives outside this repo, in `../novartis-bc/` and `../ptcg/`.
- **Novartis:** best public 0.71.
- **PTCG:** simulation agent rated about 825.

</details>

## Layout and refresh

- `competitions.json` lists each competition with its slug, local folder, notebooks and notes. Add an entry when we join a new one.
- Refresh the status table with `~/.venvs/jupyter/bin/python update_tracker.py`. It reads submissions and leaderboard rank through the Kaggle CLI.
- Competition data, caches, generated CSVs and other people's pulled notebooks are git-ignored. Re-download data with `kaggle competitions download <slug>`.

## Credits and what is ours

This repo holds only our own code and our modifications. The public notebooks we started from are linked here, not copied:

- **OFC 2027:** `ofc2027/work/base.py`, `lib.py` and most of the notebook in `ofc2027/mine/` derive from [dxeeeee / Local DAS and Stokes Templates](https://www.kaggle.com/code/dxeeeee/ofc-2027-local-das-and-stokes-templates). Our additions are the DAS cycle memory, the waterfall and the `exp*.py` ablations.
- **Name That LLM:** forked from [lightningv08 / 0.766 bi-cluster](https://www.kaggle.com/code/lightningv08/0-766-bi-cluster-phi-4-qwen3-14b-qwen3-8-27b). Only our time-guard patch, `fork_ntl_guard/make_guard.py`, is here.
- **S6E12 out-of-fold blend notebook:** its member loader (one cell) is goodpjw2008's Part 4 code, credited in the notebook. The six operations follow realvisheshbhardawaj's definitions.
- **S6E12 forks:** these were unchanged runs of [NARWHAL](https://www.kaggle.com/code/omralinovtllama/s6e12-narwhal-public-super-blend), [Part 4 OOF + GenTF bag](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-84470) and [Six ways to blend](https://www.kaggle.com/code/realvisheshbhardawaj/s6e12-0-84471-six-ways-to-blend-predictions).
- **Novartis V15:** forked from [matterhorn3838 / novartis-frontier-program](https://www.kaggle.com/code/matterhorn3838/novartis-frontier-program).
- **PTCG:** forked from [matterhorn3838's unified PIMC agent](https://www.kaggle.com/code/matterhorn3838/pokemon-challenge-updated-dsubmission-1175-2-lb).
