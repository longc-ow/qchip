# Real hardware data: plan (draft, edit freely)

**Status:** steps 1 to 4 are done, and the predictions were committed (`48c69bb`) before any
decoder ran. Stage B is done and the test shots have been opened. Stage C is done at
300,000 real shots: pretraining turns the tie into a win for the network. Stage D is done: the
network narrowly beats a much stronger fixed decoder too. Stage C at 1,000 and 100,000 is next.

## The question

On our simulator, matching with the right weights beat or tied the neural network.
But our simulator only makes errors that matching can represent: every fault flips
at most two detectors. Real chips also do things that don't fit that picture.

**Does matching still keep up on a real chip, or does the network finally earn its place?**

## The dataset (this changes the roadmap)

The roadmap says to use the data from the 2021 Nature paper, on Zenodo. **That data
isn't public**: the paper says it is available "upon reasonable request".

A later Google experiment fits better:

| | |
|---|---|
| Paper | "Suppressing quantum errors by scaling a surface code logical qubit" ([arXiv 2207.06431](https://arxiv.org/abs/2207.06431)) |
| Data | [Zenodo 6804040](https://zenodo.org/records/6804040), one zip, 315.5 MB, CC BY 4.0 |
| What we use | A distance-25 repetition code: 25 data qubits, 50 rounds, 500,000 shots |
| Also inside | Distance-3 and distance-5 surface codes, useful for the next roadmap item |

- Stored in `C:/Users/cownt/qchip-data/zenodo-6804040`, outside the repo and OneDrive. The
  checksum matches Zenodo's.
- A separate paper that analysed the same archive ([arXiv 2612.09243](https://arxiv.org/abs/2612.09243))
  says the shots are stored in the order they were taken.

## What opening it showed

- **The logical flip is the parity of all 25 data qubits**, not one qubit's flip as this
  plan first assumed. The label conversion below is corrected for that.
- **Column order is a trap.** The qubits snake across the chip, and the detector order in
  the first and last layers differs from the rest. Reading by position would silently
  scramble the data, so we read by qubit coordinates.
- **Raw measurements are included**, so the conversion can be checked against the truth. It
  gives the right flip for every data qubit, and the right label in all 5 windows, on all
  500,000 shots.
- **100 blocks of 5,000 shots**, each with its own starting pattern of 0s and 1s. The split
  below lands exactly on block edges, and no test pattern appears in training.
- **The high-energy event is near shot 57,775**, so it falls in the training shots.
- **Google's weights are included**, but only for the normal links: neighbouring checks,
  the same check a round later, and the diagonal between them. No crosstalk or long-range
  links, which our estimate can add.
- Google's own matching decoder fails 34 times on the full 25-qubit code, 30 of them near
  that event. Without those, the rate is 1.6 per 10 million rounds, the same as the paper's.

Rejected:
- Google's newer distance-29 run: 65 GB.
- IBM repetition-code data ([Zenodo 18230210](https://zenodo.org/records/18230210), 415 MB):
  the backup if the first choice doesn't work.
- Our own runs on IBM hardware: a good follow-up, but the free plan gives about 10
  minutes per 28 days.

## How a 25-qubit code becomes our 5-qubit problem

- Take 5 neighbouring data qubits and the 4 checks between them. That is a complete
  distance-5 code. Google's papers get their smaller codes the same way.
- 25 data qubits give **5 separate windows** that share no qubits.
- Why not use all 25? Google's matching decoder fails only 34 times in the whole dataset.
  That is too few to compare decoders.
- Each shot becomes 51 layers × 4 checks: 50 measured rounds, plus one worked out from
  the final data-qubit readout.

**Labels.** Google records detection events and whether the logical value flipped. We
need "was the canonical correction wrong?". The conversion is exact:
1. A running XOR over the rounds turns detection events back into raw syndromes.
2. The last layer says which neighbours differ, so there are only two options for the 25
   flips, one the opposite of the other. 25 is odd, so their parities differ, and Google's
   recorded parity picks the right one.
3. Compare the window's first qubit with what the canonical correction does to it.

## The experiment

**Split by time, not at random.** First 300,000 shots train, next 100,000 validate,
last 100,000 test (60, 20 and 20 blocks). A random split would hide drift, and one burst
of errors could land in both training and test. The test set is opened once.

**Decoders**, all trained on the same shots:
1. Matching, equal weights
2. Matching, weights estimated from the training syndromes. Three versions, chosen between
   on validation shots: near links only; near links with the outer-qubit fix (below); or
   every link found. The last gives impossible negative probabilities on this chip (see
   Stage A), so it may do badly
3. ~~The same, plus edge labels (`learn_flips`)~~ Dropped: the labels are read off shots with
   one or two detection events, and these shots have more than twenty per window
4. Matching with Google's weights, cut down to each window. They were estimated from
   detection events across the whole run, half of the test shots included (no labels),
   so this is a reference, not a fair rival
5. CNN+GRU, 3 seeds

**The outer-qubit fix.** Each window's two outer data qubits touch only one check, so their
flip rate is estimated from whatever the other links leave unexplained. On this chip the
other links look too strong, so too little is left. (In made-up shots, two neighbouring
checks going bad together causes this, and one going bad alone does not.) In the second window the left
outer qubit flips about 1.9% of the time (seen from the checks on both sides of it), but the
near-links estimate is -12%. The code then treats that flip as almost impossible: a cost of
about 12.6 where 3.3 to 4 is right. All eight outer qubits we can check this
way come out too low, not only the negative ones. The fix: always give the outer qubits the
average data-flip rate from inside their window. This needs no labels and nothing from
outside the window. Found on training shots, before any decoder ran.

**Stage A: look at the noise before decoding anything.**
- Error rate of each check over rounds and over time: does the chip drift?
- Map of which detectors fire together: any links our simulator never had?
- Generate fake shots from the estimated error model and compare them with the real ones
  (events per shot, long streaks on one check). **Any mismatch is noise that matching
  can't represent, and so the network's opening.**

**Stage B: the comparison.** Error against training shots (1,000 to 300,000), per window
and averaged.

Added while building it, before the test shots were opened:
- The network's settings are the best of three on validation shots, at 100,000 training shots.
- With few shots the network waits longer before it stops training, because the loss hardly
  moves for the first 1,000 or so steps.
- Google gives one set of weights from even-numbered shots and one from odd. Each is used on
  the other half.

**First look, validation shots only** (average error over the five windows; estimated weights
use all 300,000 training shots):

| Matching | Error |
|---|---|
| Equal weights | 12.0% |
| Estimated, with the outer-qubit fix | **10.3%** |
| Estimated, no fix | 25.7% |
| Estimated, every link | 38.7% |
| Google's weights (reference) | 10.6% |

**Stage C: simulator to real chip.** Pretrain the network on unlimited fake shots from
the estimated error model, then fine-tune on a few real ones. Compare with real shots
only, and with matching given the same real shots.

**Rules fixed in advance**
- "Better" means more than 3 paired standard errors on the same test shots, averaged over
  windows. Windows from one shot are not independent, so errors are counted per shot. We
  also check the gap across the 20 test blocks, in case the chip drifts.
- The high-energy event is in the training shots. Main results keep it; we also train
  without it, using a cutoff chosen on training shots only.
- Settings are chosen on validation shots only.

## Stage A results: what the chip's noise is like

300,000 training shots, no labels used. Run by `scripts/hardware_noise.py`; numbers in
`results/hardware/`. "Fake" shots are made up from the best error graph we could fit, scaled
so every detector fires as often as on the chip.

![Noise on the real chip](results/hardware/noise.png)

- **A. The chip drifts.** A check's firing rate moves by about 4% between blocks. Chance
  alone would give 0.5%.
- **B. Three bursts**, not one: near shots 38,000, 58,000 (Google's event) and 178,000.
  They cover 0.4% of the training shots, counting a margin on each side.
- **C. Extra links** between checks that aren't neighbours in the code but sit close
  together on the chip. They are weak: 0.4% at most, against 2-7% for normal neighbours.
- **D. The noise has a memory.** After a check fires, it is still likelier than usual to
  fire 10 to 20 rounds later. In the fakes that ends after one round. It happens at all 24
  checks, most strongly at checks 5 and 6, and it isn't drift: it vanishes when we compare with the
  next shot instead of the same one.
- **E. Real shots vary more** from one to the next (spread of 22 events, against 15).
- **F. Long streaks.** A check fires 10 or more rounds in a row 209 times per 1,000
  shots. In the fakes: 0.1 times.

**No error graph fits this chip.** To explain how often close detectors fire together, the
graph needs links that add up to 180 events per shot. The chip makes 143. Google's own
weights have the same problem (171), and our link strengths match theirs, so it isn't
a bug in our estimate. Matching can still *use* such a graph; it is just a wrong picture.

A memory like this is what leakage would look like, and the paper names leakage as an error
source. These plots don't prove that is the cause.

**What this doesn't say:** whether any of it matters for decoding. That is Stage B.

## Predictions (made before any decoder ran)

Facts to think with, from the 2021 Google paper on an earlier experiment:
- The unexpected links (crosstalk and leakage) were about 10 times weaker than the normal ones.
- *Leakage* is a qubit leaving the 0/1 states. It can disturb the same place for several
  rounds, so it isn't one fault flipping two detectors.
- Rare high-energy events hit the whole chip at once.

The picks are the author's, made before any decoder ran on this data, and the wording was
tidied afterwards. The author gave the reasons for 1 and 3. The reasons for 2, 4 and 5 were
drafted from the discussion.

1. **With 300,000 training shots, which is best: weighted matching, the CNN+GRU, or a tie?**
   - **Prediction: weighted matching wins.** Data qubits flip often enough (about 3.5% per
     round) that a check going bad for several rounds should cause real decoding mistakes, so
     the network has something to gain. But those cases are subtle, and 300,000 shots
     probably isn't enough to learn to spot them while also learning ordinary decoding as
     well as matching does.
2. **How much does estimating the weights help over equal weights?** (In our simulator: 17%
   under independent noise, 35% under crosstalk. This assumes the outer-qubit fix above.)
   - **Prediction: a little (5-20%).** Misreads and data flips are about equally common on
     average, so equal weights are already a fair guess. What is left to gain comes from
     uneven spots on the chip and from pricing diagonal errors properly.
3. **How many real shots does the network need to equal weighted matching, if it ever does?**
   - **Prediction: it never does with this design.** It may keep improving up to about 1
     million shots, then level off, because the model is too simple to pick apart the
     specific edge cases. (We only have 300,000 training shots, so this run can test the
     trend, not the plateau.)
4. **Does pretraining on fake shots help at 1,000 real shots? At 100,000?**
   - **Prediction: it helps at both.** Fake shots teach ordinary decoding for free. At 1,000
     real shots the network has seen almost nothing else, and at 100,000 it leaves more of the
     real data for learning the chip's own quirks.
5. **Will the 5 windows agree on the winner, or does it depend on the qubits?**
   - **Prediction: don't know.** The second window has the strongest memory effect, which
     should favour the network, but it is also the quietest, so there is less to gain.

## Stage B results

100,000 test shots. Average error over the five windows; the network's rows are the average
of 3 training seeds. At 300,000 shots, seeds 2 and 3 were added after the test shots had been
opened, under a rule written first (below). Seed 1 alone gave 10.24%.

| Training shots | Matching, estimated weights | CNN+GRU |
|---|---|---|
| 1,000 | 11.7% | 45.6% |
| 10,000 | 10.5% | 26.6% |
| 100,000 | 10.3% | 11.7% |
| 300,000 | 10.28% | 10.32% |

For reference, equal weights get 11.9% wrong and Google's weights 10.6%.

![Decoding the real chip](results/hardware_decoding/decoding.png)

**At 300,000 shots it is a tie on average**: the gap is 0.04 points, with a standard error of
0.03. Leaving the bursts out of training (1 seed) doesn't change that: 0.07 points, 1.9
standard errors. With less data, matching is far ahead.

**The tie hides a split that holds up.** Network minus matching, in points, at 300,000 shots:

| Data qubits | 0-4 | 5-9 | 10-14 | 15-19 | 20-24 |
|---|---|---|---|---|---|
| Seed 1 | -0.69 | -0.71 | +0.66 | +0.18 | +0.34 |
| Seed 2 | -0.70 | -0.68 | +0.98 | +0.27 | +0.43 |
| Seed 3 | -0.68 | -0.64 | +0.94 | +0.45 | +0.40 |
| **Average** | **-0.69** | **-0.68** | **+0.86** | **+0.30** | **+0.39** |
| Standard error | 0.09 | 0.06 | 0.07 | 0.06 | 0.06 |
| Better | network | network | matching | matching | matching |

| | Prediction | Outcome |
|---|---|---|
| 1 | Matching wins at 300,000 | **Wrong:** a tie. Right at 100,000 and below |
| 2 | Estimated weights help a little (5-20%) | **Right:** 14% fewer errors, with the outer-qubit fix |
| 3 | The network never catches up | **Wrong:** level at 300,000 shots, and no plateau yet |
| 4 | Pretraining helps at both sizes | Stage C |
| 5 | Don't know | They disagree: two windows to the network, three to matching |

**How the winners were called.** Rule, written before the two extra networks per window were
trained (`e51dad0`): a window goes to one side only if all three networks agree on the sign *and* their
average gap is more than 3 paired standard errors. Otherwise it is a tie. The test shots have
been seen by now, but nothing is being chosen with them: the settings and the matching
version stay fixed, and all three networks count, whatever they show. All five windows passed.

## Why does the network win on data qubits 0-9?

Written before looking at which shots either decoder gets wrong. Everything in the table is
from training shots, without labels.

| Data qubits | 0-4 | 5-9 | 10-14 | 15-19 | 20-24 |
|---|---|---|---|---|---|
| Already known: better decoder | network | network | matching | matching | matching |
| Memory: extra chance of firing again 5-15 rounds later, in points | 3.4 | 4.6 | 1.2 | 1.1 | 1.3 |
| Shots with a streak of 8 or more rounds | 6.9% | 10.5% | 4.6% | 3.5% | 3.2% |
| The same in made-up shots with no memory | 0.3% | 0.2% | 0.2% | 0.04% | 0.04% |
| Left outer qubit: flip rate matching assumes / measured | 5.3% / ? | 3.3% / 1.9% | 4.6% / 3.5% | 3.0% / 2.8% | 2.9% / 2.4% |
| Right outer qubit: assumes / measured | 5.3% / 3.4% | 3.3% / 2.8% | 4.6% / 3.0% | 3.0% / 3.1% | 2.9% / ? |

"Measured" uses the checks on both sides of the qubit, one of which is outside the group. The
two ends of the whole code (?) have a check on one side only.

**Two explanations fit:**
- **Memory.** The two groups the network wins have about three times the memory of the others.
  Matching treats every round as independent, so it can't use a long streak as a clue.
- **Wrong weights.** The outer-qubit fix gives outer qubits an average rate, and that average is
  too high in the same two groups. The network may just be avoiding our mistake. Against this:
  the rate is also well off at 10-14, where matching wins.

**The tests,** on the 100,000 test shots, with the three networks per group already trained:
1. **Where the wins come from.** Split shots by whether any check in the group fires 8 or more
   rounds in a row. What share of the network's lead comes from those shots?
2. **The same split where matching wins.** If memory is the reason, the network should gain on
   streak shots in every group, even the three it loses.
3. **Better weights.** Give matching the measured outer rates and score it again. This uses checks
   outside the group, so it is a diagnosis, not a new rival.

Streak shots also have more events, which makes them harder for both decoders. So 1 and 2 are
repeated against shots without a streak but with the same number of events.

**What counts:** a difference is real past 3 paired standard errors. For 1, more than half of the
lead is "most", 20-50% is "some", less is "little" (streak shots are 7-10% of shots, so that much
is expected by chance). For 3, the lead "survives" if at least half of it is left.

**What this can't show:** that the network detects leakage, or that the pattern holds beyond these
five groups.

**Predictions.** The picks are the author's, made before any of this ran. The reasons were
drafted from the discussion.

1. **Do streak shots explain most, some or little of the lead on 0-9?**
   - **Prediction: most.** A long streak is where matching's independence assumption fails
     worst, so it is where a decoder without that assumption has the most to gain.
2. **Does the network also do better on streak shots in the three groups it loses?**
   - **Prediction: only some of them.** These groups have a third to a half as many streak shots
     to learn from as 5-9 does, and they differ from each other, so it may not have learned the
     pattern everywhere.
3. **Does the lead survive once matching has the measured outer rates?**
   - **Prediction: no, less than half is left.** The two causes work together: a streak at the
     edge of a group is where an outer qubit priced too cheaply does the most damage, so fixing
     the price should remove much of the network's advantage on those shots.

**Correction, found on training shots after the predictions were committed but before any
decoding.** The measured rates in the table are too low. They count flips that fire both checks
in the same round, but a flip can also land between the two readings and fire one check a round
later (a diagonal). Adding those gives the full rate:

| Data qubit | 4 | 5 | 9 | 10 | 14 | 15 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|
| Matching assumes | 5.3% | 3.3% | 3.3% | 4.6% | 4.6% | 3.0% | 3.0% | 2.9% |
| Measured, same round only | 3.4% | 1.9% | 2.8% | 3.5% | 3.0% | 2.8% | 3.1% | 2.4% |
| Measured, with diagonals | 4.1% | 2.5% | 3.7% | 5.7% | 4.3% | 3.8% | 4.1% | 3.2% |

So the assumed rate is too high at qubits 4 and 5 but too low at 9. Test 3 scores both measured
versions. Prediction 3 is judged on whichever gets fewer validation shots wrong over 0-9, which
gives matching its best chance.

### Results

100,000 test shots per group. Gaps are network minus matching in points, so negative means the
network is better. Standard errors are in brackets.

| Data qubits | 0-4 | 5-9 | 10-14 | 15-19 | 20-24 |
|---|---|---|---|---|---|
| Shots with a streak | 7.1% | 10.5% | 4.6% | 3.6% | 3.3% |
| Gap on streak shots | -3.70 (0.46) | -3.64 (0.31) | -0.85 (0.47) | -4.53 (0.62) | -3.50 (0.59) |
| Gap on all other shots | -0.46 (0.09) | -0.33 (0.06) | +0.94 (0.07) | +0.48 (0.06) | +0.52 (0.06) |
| Streak shots minus equally busy shots | -0.92 (0.58) | -1.83 (0.80) | -3.52 (0.84) | -5.15 (0.97) | -4.36 (0.89) |
| Matching's error, assumed rates | 14.86% | 7.09% | 13.13% | 9.13% | 7.19% |
| Change with measured rates | +0.13 (0.06) | +0.13 (0.03) | +0.01 (0.04) | +0.01 (0.04) | +0.03 (0.02) |

| | Prediction | Outcome |
|---|---|---|
| 1 | Streak shots explain most of the lead on 0-9 | **Wrong, narrowly:** 47% (standard error 4), and "most" needed over 50%. By group: 38% and 56% |
| 2 | The network does better on streak shots in only some of the groups it loses | **Right:** yes in 15-19 and 20-24, not proven in 10-14 (1.8 standard errors) |
| 3 | Less than half the lead is left with measured rates | **Wrong:** the lead grew to 119% (standard error 6) of its size |

**What this says:**
- **The network is better on streaks.** They are 9% of the shots on 0-9 and 47% of the lead. In
  15-19 and 20-24 it beats matching by about 4 points on them while losing on everything else.
- **On 0-9, being busy explains much of that.** Against shots with equally many events, the
  extra gain from streaks passes 3 standard errors in the three groups matching wins, but not
  in 0-4 or 5-9.
- **Our outer-qubit rates are not the reason.** More accurate ones make matching slightly worse
  on 0-9. The code is not to blame: on made-up shots with independent faults, the same change
  helps in 0-4, 5-9 and 10-14 and makes no clear difference in the other two. So something about
  the real chip breaks the link between accurate rates and good decoding. We don't know what.
- **Streaks don't settle who wins a group.** On ordinary shots the network wins in 0-9 and loses
  in 10-24. With this cutoff, that is about four fifths of the difference between the two sets
  of groups, and it is still unexplained.

**The cutoff matters** (checked after seeing the results, so it doesn't change the scoring):
counting streaks of 5 or more rounds gives 73% of the lead from 21% of the shots. Counting 10 or
more gives 29% from 5%.

Not tested: qubit 0's rate, which has no check on its other side. Files: `results/hardware_wins/`.
Script: `scripts/hardware_wins.py`.

## Stage C: can pretraining turn the tie into a win?

Rules written before any network was pretrained. The 300,000-shot test comes first, because the
network and matching are tied there. The 1,000 and 100,000 tests (prediction 4) come after.

**Every group is trained the same way, 3 seeds each:**
1. **Pretrain** on 10 million made-up shots, never repeated. They come from the error rates
   that matching uses, estimated from the same 300,000 training shots, so the network gets no
   extra real data. The rates are scaled down until every check fires as often as on the chip.
   (Added before any training: unscaled, the made-up shots have 19-51% more events than real
   ones, and matching gets 1.6 to 2.6 times as many wrong. Same cause as in Stage A. Scaled ones are
   still harder than real ones in 0-4 and 10-14: matching gets 21% and 18% wrong, against 15%
   and 13% on real shots.)
2. **Fine-tune** on the 300,000 real training shots: 10 passes, with a learning rate that falls
   to zero. A tenth of the shots is held out, and the pass with the lowest loss on them is kept.
   Keeping the pretrained network unchanged is allowed.

**What it is compared with,** on the 100,000 test shots:
- Matching, the version used so far.
- **Real only:** the 300,000-shot networks from Stage B.
- **Real, then real again:** those same networks, given step 2 as well. Without this, a gain
  could come from the extra passes and the falling learning rate, not from the made-up shots.
- **Fake only:** step 1 without step 2.

**The one choice:** the starting learning rate for step 2, 0.001 or 0.0003. Each of the two
starting points gets its own, whichever has the lower validation error averaged over the groups
(seed 0).

**What counts:**
- **The network wins** if "fake, then real" has a lower error than matching by more than 3 paired
  standard errors, averaged over groups and seeds.
- **Pretraining helped** if it also beats "real, then real again" by more than 3.
- **The leftover puzzle:** on shots without a streak of 8 or more rounds, the network loses to
  matching in 10-24. If lack of practice is the reason, that gap should shrink by at least half.

**Caveat.** The test shots have been used for earlier results, and those results are part of why
300,000 comes first. No setting is chosen with them.

**Guess.** The author skipped this one. Claude's: yes, it becomes a win (about 65% sure).

### Results

**It is a win: the pretrained network gets 9.61% of test shots wrong, matching 10.28%.** That is
6.5% fewer mistakes. All numbers except the extra check are in `results/hardware_pretraining/`, from
`scripts/hardware_pretrain.py`.

| Decoder | Test error | Minus matching, points (SE) |
|---|---|---|
| Matching | 10.28% | |
| Fake only | 10.40% | +0.12 (0.02) |
| Real only | 10.32% | +0.04 (0.03) |
| Real, then real again | 10.10% | -0.18 (0.03) |
| **Fake, then real** | **9.61%** | **-0.67 (0.03)** |

Against the rules:
- **The network wins:** yes, by 24 standard errors. It wins in every group (-1.28, -1.28, -0.23,
  -0.28 and -0.30 points, from 0-4 to 20-24), and all 15 networks beat matching. The narrowest
  group, 10-14, is 3.5 standard errors.
- **Pretraining helped:** yes. It beats "real, then real again" by 0.49 points (SE 0.02), and in
  every group. About 30% of the total gain over "real only" comes from the extra passes
  alone, so the control was needed.
- **The leftover puzzle:** on shots without a streak in 10-24, the average gap to matching goes
  from +0.65 to -0.14 points. It had to halve; it changed sign. That fits lack of practice as the
  reason. The control only gets it to +0.46.

**The two kinds of shots seem to teach different things.** Gap to matching on shots with a streak,
averaged over the five groups:

| | Shots with a streak | Shots without, 10-24 |
|---|---|---|
| Fake only | -0.10 | +0.19 |
| Real, then real again | -3.95 | +0.46 |
| Fake, then real | -3.77 | -0.14 |

Made-up shots give no lead on streaks, which makes sense, since matching's error model has none.
That lead comes from real shots. What the made-up shots add is ordinary decoding. This split was
looked at after the result, so it is a description, not a test.

**One extra check, not in the rules.** The made-up shots use scaled rates and matching does not. Is
matching just missing the better rates? No: with the scaled ones it gets 10.30% wrong, 0.02
points worse (SE 0.01), and on the validation shots there is no difference.

**What this does not show:**
- Only that the network beats *our* matching, which uses links between pairs of checks. Stronger
  fixed decoders exist and were not tried here (Stage D, below, tries one).
- One chip and one run. Nothing here says that it holds on another chip or another day.
- The idea is not new: AlphaQubit (Google DeepMind) also pretrained on simulated shots and
  fine-tuned on real ones.

## Stage D: does the network beat the best fixed decoder?

Rules written before any stronger decoder has seen a real shot. So far the network has only beaten
matching, which picks the single likeliest set of errors. A better fixed decoder adds up *every*
set that explains the checks and picks the likelier answer. For a given list of errors and rates,
no decoder can do better.

Our brute-force version stops at 5 rounds. This code is only 4 checks wide, so the sum can be done
one round at a time instead, which makes 50 rounds easy.

**The network has a real chance of losing.** Published results for this kind of decoder on other
repetition-code chips:
- Up to 8.76% fewer errors than matching at distance 9 ([Cao et al., 2025](https://arxiv.org/abs/2501.03582)).
- Up to 30.6% fewer when the error rates are also learned from the checks, at larger distances
  ([2026 preprint](https://arxiv.org/abs/2602.19722)).

Our network makes 6.5% fewer. The numbers are from other chips and distances, so they are not
directly comparable.

**Three versions.** All use the same links between checks as our matching, and the same 300,000
training shots as the network:

| | Where the error rates come from | What it shows |
|---|---|---|
| A | Estimated, as for matching | What adding everything up is worth |
| B | Learned from the checks only, no answers | What better rates are worth |
| C | Learned from the checks and the answers | The fairest rival: the network sees the answers too |

B and C start from the estimated rates and improve them by gradient descent. A tenth of the
training shots is held out to decide when to stop. Each has about 750 numbers to learn per group;
the network has about 160,000.

**Choices, all made on the validation shots:** scaled or unscaled starting rates, and a learning
rate of 0.03 or 0.01. Then the version with the lowest validation error, averaged over the five
groups, becomes **the rival**. The network is not retrained or changed.

**What counts,** on the 100,000 test shots, averaged over the groups:
- **The network still wins** if its error is lower than the rival's by more than 3 paired standard
  errors.
- **The rival wins** if it is lower than the network's by more than 3. The README headline then
  changes to say so.
- **Anything else is a tie,** and is reported as one.

All three versions are reported whichever wins, and so is each group. Shots with and without a
streak are also compared: these decoders treat errors as independent, so they should have little
answer to streaks. Matching with the best version's rates is reported too, but not judged.

**Checked on made-up shots only, before writing this:**
- The round-by-round sum agrees with brute force on 5 layers, to about 1 part in a million.
- With the exact rates, it gets 1.8% to 2.7% fewer wrong than matching. 100,000 shots take about
  a second on the graphics card.
- Learning works: starting from badly wrong rates in group 10-14, error fell from 21.3% to 17.5%
  (B) and 17.9% (C) after 100,000 shots. The exact rates give 17.7% on the same 20,000 shots.

**What it can't settle.** A win would be over the best decoder *that assumes independent errors
on these links*. A fixed decoder built to handle streaks could still do better.

**Caveat.** These test shots have been used for every earlier result. No setting is chosen with
them.

**Guess.** Claude's: the network still wins on average (about 65% sure), because of 0-9. In
10-24 its lead over matching is only 1.7% to 4.1%, and there the rival could catch up or pass it.
The author did not give
one.

### Results

**The network still wins, but only just: 9.61% of test shots wrong, against 9.69% for the rival.**
The gap is 0.08 points, 3.4 standard errors, and the rule asked for more than 3. All numbers except
the extra check are in `results/hardware_likelihood/`, from `scripts/hardware_likelihood.py`.

| Decoder | Test error | Minus matching, points (SE) | Network minus this, points (SE) |
|---|---|---|---|
| Matching | 10.28% | | -0.67 (0.03) |
| A: estimated rates | 10.14% | -0.14 (0.02) | -0.54 (0.03) |
| B: learned from checks | 9.76% | -0.52 (0.03) | -0.15 (0.02) |
| **C: learned from checks and answers** | **9.69%** | -0.59 (0.03) | **-0.08 (0.02)** |
| **Network (fake, then real)** | **9.61%** | -0.67 (0.03) | |

C had the lowest validation error, so it is the rival. It closes 88% of the network's lead over
matching, with about 750 learned numbers per group instead of about 160,000.

**The win depends on the group.** Network minus rival:

| Group | All shots | With a streak | Without |
|---|---|---|---|
| 0-4 | -0.39 (0.07) | -1.59 (0.37) | -0.29 (0.07) |
| 5-9 | -0.46 (0.05) | -3.12 (0.27) | -0.15 (0.04) |
| 10-14 | **+0.35 (0.06)** | -0.26 (0.38) | +0.38 (0.06) |
| 15-19 | +0.02 (0.05) | -3.98 (0.52) | +0.17 (0.04) |
| 20-24 | +0.06 (0.05) | -3.32 (0.50) | +0.18 (0.04) |

- **The network wins 0-9, loses 10-14, and ties in 15-24.** The average win comes entirely from 0-9.
- **Its edge is mostly streaks.** It leads on streak shots in every group, clearly in four of
  five. Without a streak, the rival is better in all of 10-24. Over all groups, the 6% of shots with
  a streak move the average by -0.14 points and the other 94% by +0.06.

**Better rates and adding everything up work together.** Adding up with the estimated rates gains
0.14 points over matching. Matching with the rival's rates gains 0.12 (SE 0.03). Both together gain
0.59. Those rates were tuned for adding up, not for matching, so this is not the best that matching
could do.

**One extra check, not in the rules: the win is not safe against training luck.** The result
averages three trained networks per group. Taken one at a time, they beat the rival by 0.04, 0.13
and 0.08 points: 1.3, 4.6 and 2.7 standard errors. All three are ahead, but only one would
have passed the rule alone. The standard error covers the luck of the shots, not of training.

**The guess was right:** the network won because of 0-9, and the rival caught up in 15-24 and
passed it in 10-14.

**What this does not show:**
- That the network is better in general. It is a small win on average, on one chip and one run.
- That no fixed decoder can win. This one assumes independent errors. One that also handled streaks
  could well come out ahead, since streaks are most of the network's edge.

## Build order

1. ~~Download and open the archive, read its README, confirm the format.~~ Done
2. ~~Loader.~~ Done. `qchip/hardware.py`: read the files, cut windows, convert labels. Tests: the
   conversion on a 7-qubit code from our simulator, which runs without the download, and the
   check against raw measurements, skipped if the data isn't there
3. ~~Stage A plots.~~ Done. *Look at them together before predicting.*
4. ~~Commit your predictions~~ Done
5. ~~Stage B~~ Done (`scripts/hardware_study.py`). Then Stage C: done at 300,000
   shots (`scripts/hardware_pretrain.py`), 1,000 and 100,000 still to do. Stage D: done
   (`scripts/hardware_likelihood.py`)
6. README section; the dataset stays out of git, with the source and licence credited

**Cost.** Timed on this machine: about 12 seconds per epoch per 100,000 shots at this
size. Assuming about 40 epochs per fit, Stage B is roughly 5 hours unattended (3 seeds up to
100,000 shots, 1 seed at 300,000). Matching takes seconds.

**Known risk.** With 204 detectors there are about 20,000 possible pairs, so our "3
standard errors" cutoff lets in about 28 links that aren't real. We may need a stricter
cutoff, chosen on validation shots.

## What each result would mean

- **Matching wins or ties:** real noise on this chip is close to what a graph can describe.
  The simulator's conclusion holds on hardware.
- **The network wins:** Stage A should show why. If it can't, the claim is only
  "it wins", not "it learned leakage".
- **It depends on the window:** probably the most interesting; look at what is different
  about those qubits.

## Decisions for you

- [x] Download the 315.5 MB zip from Zenodo 6804040
- [x] Build steps 2 and 3 (the loader and the noise plots)
- [x] Your five predictions (before Stage B)
- [ ] OK to replace the roadmap item in the README? Suggested text:

  > Real hardware data: decode Google Quantum AI's distance-25 repetition-code run (50
  > rounds, 500,000 shots; Zenodo 6804040, from "Suppressing quantum errors by scaling a
  > surface code logical qubit"), cut into distance-5 windows. Compare the CNN+GRU with
  > matching weighted from the same data, and test pretraining on simulated shots.
