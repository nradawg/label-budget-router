# label-budget-router

Spend a labeling budget where it moves the estimate, and keep the inclusion probability that made each label possible.

```ts
import { LabelCampaign, estimatePoolMean, calibrateThreshold } from 'label-budget-router';

const campaign = new LabelCampaign({ pool: itemIds, seed: 20260815 });

// Round 1: take the 200 most uncertain outright. This is a certainty stratum,
// not a sample, and the ledger records it as one.
const greedy = campaign.drawTopK({ count: 200, priority: uncertainty });
for (const id of greedy.selected) campaign.label(id, agreedWithModel(id) ? 1 : 0);

// Round 2: route 300 more labels across everything still unlabeled, weighted
// toward uncertainty but with a floor of 0.15 so nothing is unreachable.
const sweep = campaign.drawRound({ budget: 300, floor: 0.15, priority: uncertainty });
for (const id of sweep.selected) campaign.label(id, agreedWithModel(id) ? 1 : 0);

const agreement = estimatePoolMean(campaign, { value: (_id, label) => label });
// { estimate: 0.595, standardError: 0.040, estimator: 'horvitz-thompson', ... }

const threshold = calibrateThreshold(campaign, { score: nonconformity, alpha: 0.1 });
// { threshold: ..., guarantee: 'approximate', effectiveSampleSize: 351.1, ... }
```

## Averaging the labeled set is one line and wrong

Take a pool of 1000 items where the annotators agree with the model 56.4 percent of the time. Label the 200 the model is least sure about, count the agreements, divide by 200. The answer is 31.0 percent.

Nothing in that calculation is a mistake. Every label is correct, the arithmetic is right, and the number is a true statement about those 200 items. It is off by 25 points as a claim about the pool, because the items were selected by the very quantity being measured, and the sum has no idea that happened.

Keep labeling and it does not converge. After the randomized sweep above, 513 items carry labels and the plain average over all of them is 45.2 percent, still 11 points low. More data pulls a biased estimator toward its own bias, not toward the truth.

So the labeled set on its own is not enough to compute anything about the pool with. What is missing is the chance each item had of getting here, and that number exists only at selection time. This library writes it down then and refuses to work without it:

```ts
estimatePoolMean(campaign, { value: (_id, label) => label });
// LabelBudgetError: Round 0 left 800 of its 1000 frame items with an
// inclusion probability of zero, so this campaign cannot support an estimate
// about the pool. ...
```

Weighting each sampled item by the reciprocal of its inclusion probability undoes exactly the distortion the routing introduced. Over 400 independent draws on a smaller pool whose true rate is 0.5575, the weighted estimator averages 0.5530 and the unweighted average of the same draws averages 0.3870.

## Only the last round has to be random

The obvious reading of the above is that greedy selection is banned. It is not, and the reason is worth spelling out, because it is what makes the library usable.

Write the pool total as `T`. At the moment round `R` starts, the items already selected form a set `L` whose labels are known, and the rest form the frame `F`. The estimator is

```
That = sum over L of y_i  +  sum over the round R sample of y_i / pi_i
```

Conditional on everything that happened before round `R`, the first term is a constant and the second has expectation `sum over F of y_i`. Together they come to `T` exactly. That holds no matter how the earlier rounds chose their items: greedily, adaptively, by a model retrained between rounds, or by an analyst picking favourites. All of that adaptivity is absorbed into the conditioning.

The entire guarantee therefore rests on one thing: round `R` has to be a probability sample of everything left. That is the single structural check the estimators run, and the only one they need.

Which is why `drawTopK` exists and records a probability of exactly 1 for what it takes. A greedy round followed by a randomized sweep is unbiased for the pool. A greedy round on its own is not, and neither is a campaign that ends on one:

```ts
// LabelBudgetError: ... Draw a randomized round over the remaining frame with
// a positive floor, or pass throughRound: 0 to estimate as of the last round
// that covered its whole frame.
```

Taking the whole remaining frame also counts, since a census needs no randomization. In that case the estimate is exact and the standard error is zero, and it falls out of the same formula rather than needing a special case.

## The floor is required, and that is deliberate

`drawRound` has no default for `floor`. It is the knob that decides whether the round produces an estimate at all, and defaulting it would hide that decision inside the library.

An inclusion probability of zero is not a small probability. An item at zero contributes an infinite weight if it somehow gets labeled and is unrepresented by construction if it does not, so the part of the total it belongs to is not identified by anything in the sample. No weighting scheme recovers it. The floor is what buys identification, and it is not free: a floor of 0.05 across 800 items costs 40 labels of the budget before any routing happens. The planner says so when the arithmetic does not work out:

```
A floor of 0.2 across 100 frame items already costs 20 labels in expectation,
which is more than the budget of 5. Positivity is not free: every item you keep
reachable consumes part of the budget.
```

The router itself is a water filling solve rather than a normalisation. The one-line version, `pi_i = budget * s_i / sum(s)`, returns values above 1 as soon as the priorities are concentrated, which is the situation routing a budget is for. A probability above 1 means the draw always takes the item, so the number written into the ledger is not the probability that applied and every `1 / pi` weight built from it is too small. Clamping at 1 without redistributing under-spends the budget instead. So this solves for the scale factor `lambda` in

```
sum_i clip(lambda * s_i, floor, 1) = budget
```

by bisection, which is monotone, and applies the clipping before the sum so the budget constraint holds on the numbers that are actually recorded.

Selection is Poisson: an independent Bernoulli draw per item. A fixed size design would give a tidier batch, but the unbiased variance of a Horvitz-Thompson total under a fixed size unequal-probability design needs the joint inclusion probability of every pair of items, and those are not available in closed form. Independence makes the variance a plain sum over the selected items and exactly unbiased, at the cost of a batch size that varies around the budget. The round record reports both the expectation and what was actually drawn.

## Conformal thresholds break the same way, and more quietly

Split conformal takes the `ceil((n+1)(1-alpha))/n` empirical quantile of the calibration scores and gets marginal coverage from exchangeability between the calibration points and the next test point. A routed budget destroys that exchangeability, and the quantile arithmetic cannot tell.

The direction depends on which way the routing leaned, and only one of the two is loud. Ask for 90 percent coverage on a budget routed toward the items the model finds easy, and across 120 replications the unweighted threshold delivers 72.7 percent coverage on the pool. Not once in 120 draws does it reach 90. Route toward the hard items instead and the same code delivers 96.7 percent: still wrong, but wrong in the direction that only wastes capacity.

`calibrateThreshold` inverts the design weighted empirical distribution instead, so the quantile is taken against an estimate of the pool's score distribution rather than of the labeled set's. On the same 120 replications it lands at 90.2 percent and 91.8 percent respectively.

Two things come back on the result rather than being left in the documentation. `guarantee` is the string `'approximate'`, because the weighted quantile is consistent and not exact, and claiming otherwise would be the same category of error the library is about. And the finite sample inflation uses the Kish effective sample size in place of `n`, because a hundred labels carrying wildly unequal weights do not do the work of a hundred equal ones. When the requested coverage is out of reach, that shows up as a refusal instead of as the largest observed score:

```
An alpha of 0.001 asks for 99.9 percent coverage, which split conformal cannot
certify from an effective sample size of 98.9: it needs at least 999. The 149
labeled items lose effective size because their design weights are unequal, so
raising the raw count helps less than flattening the routing does.
```

An implementation without that check returns the maximum of the calibration scores and reports it as a 99.9 percent threshold.

## Domains, ratios, and the type that keeps them apart

`estimatePoolMean` accepts a `domain` predicate, and its signature is `(id: ItemId) => boolean`. The label is not passed in, and that omission is load bearing. A domain defined by pool information has a known size, so dividing a weighted total by a known count is available and the result is unbiased. A domain defined by the label, such as agreement among the items an annotator marked relevant, has an unknown size in the pool and needs a ratio of two weighted totals instead, which is consistent rather than unbiased and carries a linearised standard error. Making the label unreachable from `DomainFn` means the wrong estimator cannot be reached by accident. `estimateRatio` is where the label-defined case lives, and it reports `unbiased: false` on every result.

`unweightedLabeledMean` is also exported, because sometimes the average over the batch is genuinely the thing you want and hiding it would only push people to compute it by hand. It never runs the design checks, it makes no claim about the pool, and it says so in a field: `isPoolEstimate: false`.

## The ledger, and the one thing it cannot check

Inclusion probabilities are only useful if they survive the days between drawing a batch and getting it back from the annotators, so `toJSON` and `fromJSON` round-trip the whole campaign. Restoring re-derives each round's frame from the rounds before it and rejects a ledger whose round order, frame sizes, selection lists, or probabilities no longer agree.

`recordExternalRound` accepts a design some other system drew. It checks that the numbers are coherent: every frame item covered, every value in range, and a positive probability behind every item that was actually selected, since an event that happened did not have probability zero. It cannot check that the supplied numbers are the probabilities that really applied. If your sampler reports something other than what it did, this library will faithfully weight by the lie.

## Known limitations

**Poisson sampling means the batch size is random.** The realised size has a standard deviation of roughly `sqrt(sum of pi * (1 - pi))`, so a budget of 300 typically returns somewhere in the high 280s to low 310s. If you need exactly `k` labels per batch, this is the wrong design, and swapping in a fixed size one would cost the closed form variance estimator.

**The variance estimator is unbiased, not robust.** It is the Horvitz-Thompson form, which is exact in expectation but noisy when a small inclusion probability meets a large value, since that pair contributes a term of order `y^2 / pi^2`. A low floor buys you cheap coverage and expensive standard errors. If your reported interval looks implausibly wide, raise the floor rather than the estimator.

**Only the final round's randomization is used.** Earlier probability rounds enter as a certainty stratum at weight 1, which is valid but discards the information their randomization carried. A combined estimator across rounds would be more efficient. It would also need the joint structure across adaptively chosen frames, which is exactly the thing that is hard to get right, so it is not here.

**Conformal coverage is asymptotic in the effective sample size.** The design weighted quantile restores the right target distribution but not the exact finite sample split conformal guarantee, and the `(n_eff + 1) / n_eff` inflation is a continuous analogue of the standard correction rather than a proof. On an effective sample size in the tens, treat the threshold as approximate.

**Labels are numbers.** Encode categories as integers and encode agreement as 1 and 0. This keeps the finiteness check meaningful and keeps the weighted sums honest, at the cost of an encoding step for categorical work.

**The ledger keeps one entry per selected item per round.** For a pool in the millions over many rounds, that is the memory cost, and the serialised form grows with it.

**Nonresponse is refused, not modeled.** A selected item without a label blocks the estimate. Dropping it and averaging the rest would treat missingness as another stage of random selection, and it is not: annotators skip the hard cases, which are exactly what a routed budget concentrates on. Either finish the batch or estimate through an earlier round with `throughRound`.

## Test

```bash
npm install
npm test   # 108 tests: budget routing, positivity refusals, unbiasedness under
           # adaptive selection, ledger tampering, conformal coverage
```

The statistical claims are tested as claims. The unbiasedness tests run hundreds of independent draws against a pool whose truth is known and check that the estimator averages to it while the naive one does not, and the conformal tests measure realised coverage on the whole pool rather than trusting the level that was requested.

## License

MIT
