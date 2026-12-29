# Seventy-Five Snaps: A Rookie Lineman's First NFL Games Beat His Combine Tracking and Sharpen His Draft Slot

*NFL Big Data Bowl 2027 · Open Track · Companion notebook: [Seventy-Five Snaps](https://www.kaggle.com/code/fanbyprinciple/seventy-five-snaps-rookie-ol)*

## The decision this informs

Every September an offensive line coach starts a rookie with two kinds of evidence:
- **from draft day:** draft slot, measurements, stopwatch times and now 10 Hz Combine tracking;
- **from the season:** whatever builds up week by week once he plays.

The practical question is **what to trust, and when to update.** A coach who updates too early overreacts to one bad series. One who updates too late keeps sending help to a lineman who no longer needs it, or keeps trusting one who does.

We answer this for pass protection. We measure the same movement at the Combine and in NFL games, test how repeatable each is, and then compare draft-day information with a rookie's first NFL snaps as forecasts of the pressure he allows later.

**For staff in a hurry:**

1. **The Combine drop drill, as tracked, cannot rank linemen.** A lineman's two reps do not agree. Rep-to-rep correlation is between −0.09 and 0.14 for set depth, depending on how the start of the rep is defined, and about zero for width. Every interval includes zero.
2. **Draft slot does carry signal**, r = 0.36 [0.12, 0.56] with pressure allowed across 62 drafted rookies.
3. **About 75 pass-block snaps, three to four games, sharpen that picture considerably.** A rookie's own pressure data then forecasts his later pressure at r = 0.49. On top of draft slot, it raises the share of later pressure explained from 2% to 33% among linemen who kept playing, and it clearly beats the Combine drill.
4. **Don't grade a single set.** On any one snap a deeper set goes with *more* pressure. Across linemen, it does not.

## Data and measures

We study the 2023–2025 rookie tackles, guards and centers in regular-season pass protection: 87 linemen and 30,704 snaps. We exclude play-action, screens and snaps nullified by penalty.

**Outcome.** On every snap we use Next Gen Stats `peak_pressure_probability_allowed`, adjusted for dropback duration, down, distance and alignment (tackle or interior). We prefer it to the yes/no "pressure allowed" because it is far more stable. Over 100 snaps, a lineman's average repeats at 0.52, against 0.34 for the binary rate.

**Movement.** We read where the lineman is **0.6 s after the snap**:
- **set depth:** his retreat from the line of scrimmage;
- **set width:** his lateral movement.

The 0.6 s point was chosen after exploring 0.5–1.0 s. For the main set-depth comparison, every horizon gives the same answer. At the Combine, the closest drill is `PASS_RUSH_DROP`, which 118 linemen ran twice, once to each side. We read the same 0.6 s position, measured from sustained movement onset along the drill axis, after removing differences between draft classes and between left and right.

![Figure 1](fig1_measurement.png)

*Figure 1. One rookie tackle's two Combine drop reps (left) and 40 of his 1,027 NFL pass sets (right). Orange dots mark the position 0.6 s in. At the Combine, "time zero" has to be inferred from movement onset (×), because there is no snap.*

That last point matters beyond athleticism. An NFL set starts at a tracked `ball_snap`. A Combine rep starts whenever the athlete goes, so we must define the start from the tracking. The delay between the start of the recording and the athlete's first movement does not repeat across a lineman's two reps (r = −0.04).

## Finding 1: NFL sets repeat; the Combine drill, as recorded, does not

We measure repeatability with split-half reliability. For each lineman we average two random, disjoint sets of *n* snaps and correlate the halves across linemen, within tackles and interior linemen separately. At the Combine, we correlate rep 1 with rep 2.

![Figure 2](fig2_reliability.png)

*Figure 2. Reliability as repetitions accumulate. NFL set depth passes 0.7 within about 11 snaps. Set width, pressure probability and binary pressure take progressively longer. The diamonds at "1 rep" are the Combine drop drill.*

| Measure | Single-rep reliability | One NFL game (21 sets) |
|---|---|---|
| NFL set depth | 0.18 | 0.82 |
| NFL set width | 0.09 | 0.68 |

| Combine drop drill, by onset threshold | 0.5 yd/s | 1.0 yd/s | 1.5 yd/s |
|---|---|---|---|
| Depth, rep 1 vs rep 2 | −0.09 | 0.14 [−0.04, 0.31] | −0.08 |
| Width, rep 1 vs rep 2 | −0.02 | −0.04 | 0.06 |

*Table 1. Repeatability. A starter averages 21 non-play-action pass sets a game. Combine values are for 118 linemen with two reps; every Combine interval includes zero.*

A single NFL snap is noisy too, but a game supplies 21 of them, and the average becomes a stable trait. At the Combine there is no stable signal to average. Even at its best estimate, r = 0.14, depth would need about 28 reps to match one game, and the plausible range runs from 10 reps to never.

We disclose one change in our own analysis. Before removing left/right differences, drill width appeared to repeat at 0.35. That came from the two reps going to opposite sides, not from the athlete.

Pressure allowed is noisier still: it needs about 50 snaps to reach 0.4. One bad game should not move a coach's view much.

## Finding 2: a deep set on one snap is not a grade

**Within** a lineman, a snap on which he is one yard deeper at 0.6 s carries pressure probability **0.13 higher** (t = 19), even after adjusting for dropback duration. That may reflect the protection call, or a rusher who is already winning.

**Across** linemen, the relationship disappears: −0.04 per yard, t = −1.2, over 64 linemen with at least 80 snaps.

![Figure 3](fig3_two_levels.png)

*Figure 3. Each dot is a lineman's average depth and adjusted pressure; the black line is the fit across linemen. The orange segments show the within-lineman slope, snap to snap.*

Set depth is a stable trait (Figure 2), but it does not forecast pressure (Figure 4). It describes *how* a lineman sets, not *how well*.

## Finding 3: what forecasts the pressure a rookie allows later?

We fix one cohort, **the 49 linemen with at least 225 pass-block snaps**, and one target, **their average adjusted pressure on every snap after the first 75**. Only the predictor changes:
- **draft-day information:** draft slot, weight, 10-yard split, short shuttle and Combine drop-drill depth;
- **the rookie's own first *N* snaps.**

Predictors are centred within position group and oriented so that a positive *r* means the predictor points the right way. The intervals are 95% bootstraps over linemen.

![Figure 4](fig4_race.png)

*Figure 4. Left: every predictor against the same target. Right: the paired advantage of first-N pressure over draft slot (same 48 drafted linemen, same resamples).*

**Draft day.** In this cohort no draft-day measure clears zero: draft slot 0.16 (48 linemen), weight 0.10 (49), 10-yard split −0.20 (39), short shuttle 0.09 (25) and Combine drop drill −0.09 (48).

Draft slot is weak here because the cohort is restricted to linemen who kept playing. Across all 62 drafted rookies with 80 or more snaps, it correlates **0.36 [0.12, 0.56]** with pressure allowed. Draft slot is useful; the drill is not.

**In-season.** The rookie's own pressure data improves steadily:

| Snaps observed | 10 | 25 | 50 | 75 |
|---|---|---|---|---|
| *r* with later pressure | 0.18 | 0.22 | 0.34 [0.01, 0.60] | **0.49 [0.25, 0.67]** |

At 75 snaps it beats the Combine drill decisively, with a paired advantage of +0.62 [0.25, 0.91]. Its advantage over draft slot is +0.37 [0.02, 0.70]. The test is only borderline: with the target moved to snaps after 100, the interval just includes zero (+0.30 [−0.08, 0.73]).

The clearer result is that **the two combine well.** Draft slot alone explains 2% of later pressure in this cohort. Adding first-75-snap pressure raises that to **33%** (t = 4.6), while draft slot keeps a role (t = 1.9).

**The working rule:**
- **Before about 50 snaps:** lean on draft slot.
- **From about 75 snaps** (the first point we tested where the rookie's own data clears zero): blend in his NGS pressure data, which by then carries most of the forecast.
- **Combine drop-drill tracking, as recorded:** set it aside.

## A weekly card

Teams can run this every Tuesday. After 75 pass-block snaps, shrink each rookie's adjusted pressure towards his position mean, using its 75-snap reliability. Show an 80% predictive interval that includes the noise in the games still to come.

![Figure 5](fig5_card.png)

*Figure 5. All 49 cohort rookies (position, draft pick). Teal: the forecast after 75 snaps, with 80% predictive interval. Orange ×: what he actually allowed on all later snaps. The forecasts correlate 0.49 with outcomes, and the intervals cover 76% of them (nominal 80%). The best quarter of forecasts later averaged −0.016 against position, the worst quarter +0.013.*

The card shows its misses. Tyler Booker, Joe Alt and Zach Frazier played much better than their first 75 snaps suggested; Will Campbell and Delmar Glaze played worse. It ranks where to spend film and help. It is not a verdict.

## What we would change at the Combine

1. **Give the drill a snap.** A cue recorded in the tracking would give every rep a true time zero. As recorded, the start of the rep is not repeatable, and neither is anything measured from it.
2. **Run more reps.** Even at the most favourable estimate, depth needs about 28 reps to match one NFL game.
3. **Publish repeatability with every tracking metric.** A drill number without a rep-to-rep correlation cannot be read.

## Limits

- **Small samples.** 49 linemen form the forecast cohort, so the intervals are wide.
- **Shared context.** Early and later snaps share a team, scheme, quarterback and opponents, so part of the 0.49 is the situation and not only the player.
- **Survivorship.** The cohort is linemen who played 225 or more snaps, which is also why draft slot looks weaker there.
- **One drill.** `PASS_RUSH_DROP` is the only OL drill with two reps per lineman.
- **Model output.** NGS pressure probability is a model, not an observed sack or hit.

**Related work.** *Indy or Tape?* (OlsOls4) prices a Combine workout in games of NFL *movement* evidence for receivers and pass rushers. *It Takes Two to Set* (P. Burov) and *Beyond the 40* (N. Jacob) study OL pass protection, and D. Afshar audits the Combine tracking. Our contribution is the repeatability comparison between Combine and NFL tracking for the lineman's set, and a fixed-cohort forecast test of draft-day information against a rookie's first NFL snaps.

## Appendix: reproducibility

The public notebook [Seventy-Five Snaps](https://www.kaggle.com/code/fanbyprinciple/seventy-five-snaps-rookie-ol) produces every number, figure and table from the competition files alone, with no external data. Definitions:
- **Set position:** measured 0.6 s after `ball_snap`, or after sustained Combine onset (speed above 1 yd/s for three frames; 0.5 and 1.5 yd/s are shown as checks).
- **Plays:** regular season only, excluding play-action (tracking event) and screens (play description or negative air yards).
- **Pressure adjustment:** OLS on dropback duration, down, distance and position group.
- **Reliability:** 20 random split-halves.
- **Intervals:** 4,000 bootstrap resamples of linemen; Fisher intervals for the Combine rep correlations.
