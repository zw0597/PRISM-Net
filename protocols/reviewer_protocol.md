# Two additional experiments — protocol written 2026-11-13 16:10 (UTC+8), before any of their results was computed
Both are run once and reported in the paper whatever their direction.

## R1. PGA against generic input standardisation (zero-label, SWRD test half)
Question: does the physics-guided two-parameter alignment (PGA-R) do better than standard, physics-agnostic
intensity standardisation applied at the same level (per radiograph, no labels, classifier unchanged)?
Baselines (per radiograph, pooled pixels of its tiles; source = the same RIAWELC tile subset used by PGA, every third tile):
  ZS-R : linear moment matching in intensity, J = clip((I - mean_t)/std_t * std_s + mean_s, 0, 1).
  HM-R : exact histogram matching, J = F_s^{-1}(F_t(I)) on the 256 grey levels (CDF matching to the pooled source histogram).
Each is evaluated alone and with AdaBN (statistics re-estimated on the transformed U tiles), exactly as PGA-R was:
all models of the paper, five fold models each, frozen weights, test half (793 radiographs).
Reported: accuracy per model; radiograph-bootstrap interval (10^4, rng 0) of PGA-R minus each baseline, per model,
alone and with AdaBN; number of models for which the difference is significantly positive / negative;
the mean difference over models.

## R2. Weld-literature baseline: VGG-style network
RIAWELC studies that report the highest accuracies use VGG-style networks. We add VGG-11 with batch normalisation
(torchvision `vgg11_bn` convolutional part, global average pooling, one linear layer; grey tile replicated to three
channels as for the other torchvision models), trained from scratch with exactly the baseline recipe
(1000 AdamW steps, batch 64, lr 2e-3, wd 0.05, same augmentation, cross-entropy, seed 0, 80 px), on the official split and
on the five film-grouped folds. Because one run takes ~4x longer than ResNet-18, two CPU threads are used per run.
It then enters every analysis in which the other baselines appear: main table, film-level tests, per-class F1,
corruptions, conformal sets, nested selection pool, SWRD frozen test, recalibration, AdaBN, PGA and R1.
No hyper-parameter is tuned for it (none was tuned for any baseline).

## R3. Seed repetition of the strongest baseline (written 2026-11-14, before any seed-1/2 VGG-11 result exists)
VGG-11 became the strongest baseline with a single seed, whereas PRISM-Net and ResNet-18 have three. VGG-11 is retrained
with seeds 1 and 2 on all five film-grouped folds, with exactly the recipe of R2 (1000 AdamW steps, batch 64, lr 2e-3,
wd 0.05, 80 px, two CPU threads). No other setting is changed and no PRISM-Net run is added or repeated.
Analysis, identical to the existing seed study (make_seed_tex.py): accuracy per seed and fold; mean over folds per seed and
its std over seeds; PRISM-Net vs VGG-11 on film accuracies averaged over the three seeds (tile-weighted difference, film
bootstrap 10^4 draws rng 0, Wilcoxon over 29 films, films won/lost); number of the 15 seed-fold pairs won.
Reporting: the three-seed table and the comparison go into the paper whatever the direction (PRISM-Net significantly
ahead, indistinguishable, or VGG-11 ahead), and every statement about VGG-11 in abstract, results, limitations and
conclusion is aligned with the three-seed result. All single-seed tables stay on seed 0 for all models, as before.

## R4. Longer training budget (written 2026-11-19 09:35 UTC+8, before any long-budget run exists)
Question: do the main conclusions on the film-grouped protocol depend on the short common budget (1000 steps, ~5 epochs)?
Models: PRISM-Net (prismr+paug), ResNet-18 (its trunk), VGG-11 (strongest baseline). Recipe identical to the paper
(AdamW, batch 64, peak lr 2e-3, wd 0.05, 80 px, same augmentation and losses, seed 0, two CPU threads) except
--iters 3000 (three times the budget; warm-up and cosine decay scale with the budget as coded). Five film-grouped folds.
Output to results_long/. For robustness to container interruptions, training saves a resumable checkpoint (weights,
optimiser, scheduler, step, all RNG states) after every epoch; a resumed run is bit-for-bit the uninterrupted run.
Analysis (make_long_tex.py): per model and fold test accuracy, mean +- std over folds, ECE (15 bins), mean accuracy over
the 15 corruptions; change from 1000 to 3000 steps per model; PRISM-Net vs ResNet-18 and vs VGG-11 at 3000 steps with the
same film-level analysis as the main table (tile-weighted difference, film bootstrap 10^4 draws rng 0, Wilcoxon over
the 29 films, films won/lost). Reporting: a table and a paragraph in the paper whatever the direction; if the ranking
or any significance statement changes at 3000 steps, the abstract, results and conclusion are aligned with it.
The single-budget tables of the paper stay on 1000 steps (all 15 models share that budget). No other setting is tuned.
R4 addendum (written 2026-11-19 09:55 UTC+8, still before any long-budget result exists): the authors' GPU machine is
used instead of the 2-core container. To keep the comparison within one hardware/software stack, BOTH budgets
(1000 and 3000 steps) are run on that GPU for the three models (30 runs, outputs results_gpu_1000/ and results_gpu_3000/);
GPU kernels are not bit-identical to the CPU runs of the paper, so the R4 table compares GPU-1000 with GPU-3000 and the
film-level tests use GPU-3000. The container CPU run started at 09:40 is a fallback only: it is stopped once the first
GPU run has finished correctly, and its results are not used if the GPU set completes. Everything else as in R4.
R4 addendum 2 (written 2026-11-22, before any R4 result exists; the only earlier GPU attempt crashed in its first step
with an MPS complex-multiply assertion in torch 2.2.2 and produced no result): the GPU runs use a separate environment
.venv_mps (Python 3.11, torch 2.15.0, torchvision 0.29.2) on the authors' Apple M5 Max (MPS backend; the FFT of RASG falls
back to the CPU where MPS lacks a kernel). Two runs execute concurrently. Both budgets are run in this same stack, exactly as
in addendum 1; train.py, models.py, the recipe and the seed are unchanged. Analysis and reporting as fixed above.

R4 addendum 3 (written 2026-11-22 05:40 UTC+8, after 10 of the 30 runs had finished; nothing in the analysis is changed):
the first R4 driver ran as a child of an interactive session and was killed together with it at about 01:56, during
resnet18 fold 1 (1000 steps, after epoch 1) and vgg11_bn fold 1 (3000 steps, after epoch 6). It was restarted at 05:29 in
a detached screen session with the unchanged run_r4_mps.sh: finished runs are skipped and the two interrupted runs resume
from their per-epoch checkpoints (weights, optimiser, scheduler, step, RNG states). On MPS a resumed run need not be
bit-identical to an uninterrupted one; the two affected runs are named in the paper. Analysis and reporting as fixed above.

## R5. Class-conditional coverage of the conformal sets (written 2026-11-22, before it was computed)
Question (anticipated reviewer question for safety-critical classes such as CR): is the 90% marginal coverage of the
split-conformal sets on unseen films distributed evenly over the classes, and what does class-conditional (Mondrian)
calibration cost? Data: the existing seed-0 film-grouped predictions of all 15 models (no retraining).
Analysis (cp_class.py): for eps in {0.10, 0.05}, per fold: (a) standard split conformal as in the paper (LAC score,
threshold from the validation films); (b) Mondrian split conformal, one threshold per class from the validation tiles
of that class, set = {k : 1 - p_k <= q_k}. Report per class the empirical coverage (mean over folds), mean set size,
singleton fraction, and the worst-class coverage. Reported in the paper whatever the outcome.

## R6. Longer budget for all fifteen models (written 2026-11-22 08:11 UTC+8, before any R6 run exists)
Question: R4 showed that tripling the budget raises ResNet-18 and VGG-11 by about 2 points and PRISM-Net by 0.7, so the
ranking of Table III (1000 steps) may depend on the short budget for the other twelve models as well. R6 extends the
3000-step GPU arm of R4 to every model of Table III.
Runs: the 12 models not covered by R4 (prismx+paug, mobilenet_v3_small, shufflenet_v2_x1_0, efficientnet_b0, vit, gfnet,
convnextv2_atto, repvit_m0_9, mobilenetv4_conv_small, resnet18+paug, mobilenet_v3_small+paug, gfnet+paug) x five
film-grouped folds x 3000 steps, seed 0, exactly the R4 command (run_r6_mps.sh; same train.py, models.py, recipe and
.venv_mps stack; up to three runs concurrently). The 15 R4 runs at 3000 steps are reused unchanged. A smoke test of 20
steps per model (no evaluation of corruptions, output /tmp, discarded) was run before this protocol only to check that
every model runs on MPS. 3000 steps (about 15 epochs) is kept from R4 so that the two sets form one table; it is not a
claim of convergence, and the final training loss/accuracy are reported in the supplement.
Analysis (r6_analysis.py, written now): for all 15 models at 3000 steps, mean +- std over folds of accuracy, macro-F1,
ECE (15 bins) and mCA (mean accuracy over the 15 corruption levels); PRISM-Net vs each of the 14 baselines with the
film-level analysis of Table IV (tile-weighted difference, film bootstrap 10^4 draws rng 0, two-sided Wilcoxon over the
29 films, films won/lost) and Holm's correction over the 14 Wilcoxon p-values.
Reporting: the 15-model table replaces the 3-model R4 table in Section V-E (the 1000/3000 comparison of R4 stays in the
text), whatever the outcome. Table III and all analyses built on its models (robustness, reliability, external test,
adaptation) stay on the 1000-step CPU models, since those were fixed before the external test. If PRISM-Net is not the
most accurate model at 3000 steps, or any statement of the abstract, contributions or conclusion about its rank or about
significance does not hold at 3000 steps, those statements are rewritten to state the 3000-step result.
Dry run of r6_analysis.py (2026-11-22 ~08:20, before any R6 result): restricted to the three R4 models via R6_TEST=1; it reproduces long_summary.json; outputs discarded.
r6_analysis.py frozen (md5 304c03d7a85e0845031e2c9d1264b5e1, recorded 2026-11-22 09:03 UTC+8; unchanged since the dry run, before the R6 analysis is executed).
R6 reporting note (2026-11-22, after the analysis): at the authors' request both the 15-model table (with all film-level columns) and the R4 1000/3000 table are kept in the main text; per-fold values and training losses are in the supplement. No number or analysis changed.

## R7. Two-stage decision layer with a controlled missed-defect rate (written 2026-11-22 14:05 UTC+8, before any R7 quantity was computed)
Motivation: R5 showed that the marginal 90% sets under-cover LP on unseen films. In inspection the critical error is a defect
accepted as sound (missed defect); its rate is the tile-level complement of the probability of detection (POD).
Method (no retraining; existing seed-0 film-grouped predictions of all 15 models, logits Zva on the validation films, Zte_clean_0
on the test films; probabilities: softmax for CE models, Dirichlet mean alpha/S with alpha = softplus(z)+1 for EDL models):
 Stage 1 (sound acceptance): score s = p_ND. On the validation defect tiles (y != ND, n of them) set
   tau = s_(k), the k-th smallest score, k = ceil((n+1)(1-alpha)); tau = +inf if k > n. A tile is accepted as sound iff s > tau.
   Under exchangeability of calibration and test defect tiles, P(accept | defect) <= alpha (finite sample).
 Stage 2 (defect pathway): for tiles with s <= tau, class-conditional (Mondrian) split conformal with score 1 - p_k, one
   threshold q_k per class k from the validation tiles of class k with s <= tau (conformal quantile, level 1-eps); set
   C = {k : 1 - p_k <= q_k}. A singleton C is an automatic decision; otherwise the tile is referred to the inspector.
   Guarantee: for a non-accepted test tile of class k, P(k in C) >= 1-eps under within-class exchangeability.
 Primary setting: alpha = 0.02, eps = 0.10. Sensitivity: alpha in {0.01, 0.05}, eps = 0.05.
Comparators (same predictions): (B1) marginal split conformal of the paper (eps=0.10 and eps=alpha), a tile accepted as sound iff
 C = {ND}; (B2) Mondrian conformal of R5 (eps=0.10), same acceptance rule.
Reported per model (mean over the five test folds; RIAWELC): achieved missed-defect rate MDR = P(accepted | defect), also per
 defect class and per test film (distribution over the 29 films; fraction of films with MDR > alpha); sound acceptance rate
 AR = P(accepted | ND); per-class coverage of stage 2 among non-accepted tiles; overall automatic-decision fraction and referral
 fraction; mean set size. Film-level paired comparison of PRISM-Net vs ResNet-18 and vs VGG-11 for AR and for the
 automatic-decision fraction (tile-weighted difference, film bootstrap 1e4 rng 0, Wilcoxon over films).
Secondary (RIAWELC, evidential models only): stage-1 score b_ND = (alpha_ND - 1)/S (subjective-logic belief) instead of p_ND.
Film-level guarantee note: a guarantee for a new film (each film one exchangeable unit) needs at least ceil(1/alpha)-1
 calibration films (49 for alpha = 0.02); the per-fold validation films (5-7) cannot give it, which is reported, not hidden.
SWRD (external system): stage 1 and 2 recalibrated on the tiles of 25 labeled adaptation radiographs, the same 200 draws as in the
 paper (rng 0, draw sizes 25/50/100/200 generated in that order), for every fold model, on frozen predictions and on PGA-R +
 AdaBN predictions; report test-half MDR (mean and 90th percentile over draws x folds), AR, per-class coverage, automatic
 fraction, and how often tau = +inf. Analysis script: r7_decision.py (written now, before running). Reported in the paper
 whatever the outcome; if the achieved MDR on unseen films exceeds alpha, this is stated.
r7_decision.py written before running (md5 86ea83fff6328da6b2efc1c7f648f897, 2026-11-22 14:06 UTC+8); it also reports overall per-class coverage (accepted tiles count as the set {ND}).
R7 outcome and reporting note (2026-11-22, after the analysis; nothing re-run or changed): the explicit missed-defect threshold did
not improve on the marginal rule of the paper. At alpha = 0.02 the achieved MDR on unseen films was 2.17% for PRISM-Net, 1.95% for
PRISM-Net-Lite and 2.36-4.52% for the baselines (14 of 15 models above alpha), up to 28.5% (PRISM-Net) and 71% (baselines) on single
films, and stage 2 referred about 70% of the tiles; the marginal rule (eps = 0.10) gives MDR 0.18% (PRISM-Net) at 98.5% sound
acceptance. Reported as an analysis result (main text, Section V-L, and Supplementary Table "Missed-Defect Rate"), not as a method
contribution; the marginal rule is kept.

## R8. Methodological extensions of the acquisition model (written 2026-11-22 15:03 UTC+8, before any R8 run or computation)
Goal: test whether the acquisition model can be used more deeply than as augmentation + test-time alignment. Four candidates,
all fixed now without tuning; each is adopted into the method only if it passes the decision rule below.
 (A) Orbit consistency (train_r8.py --oc 1.0): each training tile is augmented once geometrically and then twice independently by
     PAug; loss = mean of the two evidential losses + 1.0 x Jensen-Shannon divergence between the two Dirichlet means.
 (B) Canonical-acquisition training (train_r8.py --canon): every radiograph (film x digitized view) is mapped by PGA-R to a fixed
     reference acquisition (median and 1.4826 MAD of the log-intensity of the fold's training tiles), for training, validation and
     test; corrupted test tiles are canonicalized after the corruption, per radiograph, as PGA-R would be applied in practice; on
     SWRD the same per-radiograph mapping with the fold's reference is used. PAug stays on.
 (A+B) both together.
 All three: prismr+paug, five folds, seed 0, 1000 steps, the R4 GPU stack and recipe (run_r8_mps.sh). Comparator: the R4 GPU
 1000-step PRISM-Net (results_gpu_1000), plus (B0) that comparator with test-time canonicalization of the RIAWELC test radiographs.
 (C) Propagation of acquisition uncertainty (GUM Supplement 1 style, inference only): for each SWRD radiograph the PGA statistics are
     bootstrapped over its tiles (200 resamples, rng 0), giving 200 (c, g) corrections; class probabilities are averaged over 32 of
     them (rng 0). Compared with single PGA-R on frozen models.
 (D) Content-robust PGA (inference only): the radiograph statistics are computed only from its tiles with p_ND >= 0.9 under the
     model applied to the PGA-R input (fallback: all tiles if fewer than 3), and the source reference only from RIAWELC ND tiles;
     compared with PGA-R and with linear moment matching restricted to the same tiles (ZS-CR).
Endpoints. RIAWELC (A, B, A+B, B0): accuracy, macro-F1, ECE, mCA over the 15 corruption levels; film-level comparison with the
 comparator (tile-weighted difference, film bootstrap 1e4 rng 0, Wilcoxon). SWRD test half: accuracy and ECE frozen, with PGA-R
 and with PGA-R + AdaBN (U radiographs, as in the paper); radiograph-bootstrap 95% intervals (1e4, rng 0). C and D: SWRD test-half
 accuracy, ECE, NLL for all 15 models.
Decision rule (selection on validation data only): a candidate is adopted if it improves accuracy (A, B, A+B: mean over the
 validation films of the five folds; C, D: SWRD validation radiographs V) without increasing ECE by more than 1 point; among A, B,
 A+B at most one is adopted (highest validation accuracy). Test results of every candidate are reported whatever the decision.
Scripts: train_r8.py, run_r8_mps.sh, r8_eval.py (written before results). Nothing else is tuned.
r8_eval.py written before any R8 result (md5 49fd4c7869bafd7227b977bfebb78dfd, 2026-11-22 15:08 UTC+8).

R8 decisions (written 2026-11-22 17:19 UTC+8, after the R8 results): by the pre-specified rule, (A) orbit consistency is adopted (validation
 accuracy 89.8% vs 88.9%, ECE 4.5% vs 4.6%); (B) and (A+B) are not (validation accuracy 87.7%, 88.2%); (C) is not adopted (validation
 accuracy lower), its calibration effect is reported; (D) is adopted over PGA-R (higher validation accuracy for all 15 models).
 Post-hoc and disclosed: the content-restricted linear form ZS-CR, a pre-specified comparator, had higher validation accuracy than D
 for all 15 models (mean 42.9% vs 39.3%); the test results of both were visible when this was noticed. The final method therefore
 uses content-aware alignment with the linear form, chosen on the validation radiographs; the paper states that the choice was made
 after the R8 test results were known.

## R9. Final label-free chain on SWRD (written 2026-11-22 17:19 UTC+8, before any R9 quantity was computed)
Chain for every frozen fold model of the 15 CPU models (results/): (1) tiles of each radiograph with p_ND >= 0.9 under PGA-R input
 (fallback all tiles if fewer than 3) define the sound reference region; (2) content-aware alignment, linear form (CAA): the intensity
 mean and standard deviation of these tiles are matched to those of the RIAWELC sound tiles; (3) AdaBN on the CAA inputs of the U
 radiographs; (4) acquisition-uncertainty propagation (UP): the statistics of step (2) are bootstrapped over the selected tiles of each
 radiograph (200 resamples, rng 0, 32 used) and the class probabilities averaged; (5) conformal recalibration on 25 labeled pool
 radiographs (the paper's 200 draws, rng 0) at eps = 0.10.
Reported on the SWRD test half: accuracy, ECE, NLL after steps 2, 3 and 4, against the paper's chain (PGA-R, PGA-R + AdaBN);
 radiograph-bootstrap intervals (1e4, rng 0) for CAA+AdaBN vs PGA-R+AdaBN and for +UP vs without; coverage, mean set size and singleton
 fraction after step 5, for the final chain and for the paper's chain. The same chain is applied to the orbit-consistency models
 (results_r8_oc) and to their GPU comparator (results_gpu_1000). Script r9_chain.py (written now). Reported whatever the outcome.
r9_chain.py written before running (md5 12b2436326aa1d37f2c1693549abab3a, 2026-11-22 17:23 UTC+8); for the 15 CPU models the paper's stored PGA-R and PGA-R + AdaBN predictions are used.
R9 outcome and stage choice (2026-11-22 23:33 UTC+8, after R9): on the validation radiographs V, CAA alone had the highest mean
 accuracy over the 15 models (42.9%, vs 42.5% CAA+AdaBN, 42.0% +UP, 40.9% PGA-R+AdaBN) and was best for 9 of 15 models; it is therefore
 the label-free alignment of the final method (no AdaBN, no target pool). UP is kept as an optional calibration step (validation ECE
 32.4% vs 37.2%). Test results of all stages were visible when this choice was made; this is stated in the paper. Post-analysis
 r9_post.py (same procedures as r9_chain.py): CAA vs PGA-R+AdaBN radiograph-bootstrap intervals and recalibration for the CAA stage.

## R10. Unsupervised adaptation to the new system (written 2026-11-23 02:28 UTC+8, before any R10 run)
Diagnosis used to motivate R10 (validation radiographs V, PRISM-Net with CAA-L, written before R10): porosity recall 32% (28% taken
 as ND), CR taken as LP 37%; predicted PO share 10.6% against 30.3% true; class priors similar to RIAWELC. The shift is therefore
 mainly conditional, which input alignment cannot remove. R10 adapts the network with UNLABELED target tiles only.
Data: unlabeled target tiles = all tiles of the U and pool radiographs (labels never read), inputs aligned by CAA-L exactly as in R9.
 V (238 radiographs) for the choice of method; the test half once for the final numbers. No target label is used for training.
Models: PRISM-Net, ResNet-18, ResNet-18 + PAug, VGG-11 (CPU seed-0 fold models, results/), each fold model adapted separately.
Methods (all hyperparameters fixed now, taken from the original papers' defaults where applicable, not tuned):
 (a) TENT: entropy of the predicted class distribution minimized over the BN affine parameters only; Adam lr 1e-3; 2 epochs; batch 64.
 (b) SHOT-IM: information maximization (mean per-sample entropy minus entropy of the batch-mean prediction) over all parameters
     except the last linear layer (frozen); Adam lr 1e-4; 2 epochs; batch 64; random crop (pad 8) and flips.
 (c) SHOT: (b) plus pseudo-labels from weighted feature centroids (features = input of the last linear layer, cosine distance, one
     refinement), recomputed at the start of each epoch; loss IM + 0.3 x CE(pseudo); otherwise as (b).
 (d) Source-anchored class-balanced self-training: per batch 32 RIAWELC training tiles of the fold (with PAug, their own loss) +
     32 target tiles whose pseudo-label is among the 30% most confident target tiles of that predicted class (pseudo-labels fixed
     from the CAA-L predictions before adaptation); CE (EDL loss for PRISM-Net) on both; Adam lr 1e-4; 300 steps.
 For EDL models the predicted distribution is the Dirichlet mean. BN layers are in train mode during adaptation.
Endpoints: accuracy, macro-F1, per-class recall, ECE on V and on the test half; radiograph-bootstrap interval (1e4, rng 0) of each
 method minus CAA-L alone. Recalibration on 25 pool radiographs (paper's draws) for the selected method.
Decision rule: the method with the highest mean V accuracy over the four models is adopted if it exceeds CAA-L alone on V for at
 least three of the four models; otherwise none is adopted. Test results of all methods are reported whatever the decision.
Script: r10_uda.py (written before running).
r10_uda.py written before running (md5 4e256176f638346b6a51015feec18252, 2026-11-23 02:31 UTC+8).

## R11. Probability of detection (POD) on SWRD (written 2026-12-23 09:19 UTC+8, before any POD quantity was computed)
Purpose: express the detection capability of the frozen and label-free-aligned classifiers on the independent system in the hit/miss
 POD framework of MIL-HDBK-1823A, as used in NDT reliability assessment.
Data: SWRD test-half tiles of the radiographs whose polygon annotations are still available (761 of 793; the source images of the
 remaining files are no longer on this machine). Geometry check done before this protocol: the centres of all 3856 defect tiles with
 annotations are reproduced exactly (0 px) from the polygons by the extraction rule of swrd/extract.py.
Defect size a (per defect tile): equivalent diameter d = 2 sqrt(A/pi) of the area A (native detector pixels) covered by the polygons of
 the tile's class inside its 227 x 227 window (rasterised, union). Pixel pitch is not stated in the data set, so sizes are in pixels.
Hit definitions (fractional hits over the five fold models, and over the 200 recalibration draws for H2):
 H1 detection: argmax class != ND.
 H2 decision layer: the tile is not accepted as sound, i.e. its 90% conformal set is not {ND}, with the threshold recalibrated on the
    tiles of 25 labelled pool radiographs (the paper's 200 draws, rng 0).
Conditions: frozen RIAWELC models (swrd_probs.npz) and content-aware alignment CAA-L (swrd_probs_r9.npz, stage caa).
Models: PRISM-Net (primary), ResNet-18, VGG-11; a90 for all fifteen models (H1, both conditions) in the supplement.
POD model: logit POD(a) = b0 + b1 ln a, fitted by maximum likelihood with fractional responses (binomial quasi-likelihood);
 a90 = exp((ln 9 - b0)/b1); a90/95 = 95th percentile of a90 over a radiograph-cluster bootstrap (2000 resamples, rng 0); "not
 reached" if b1 <= 0 or a90 exceeds the largest observed size. Pointwise 95% bands of POD(a) from the same bootstrap.
False-call rate (FCR): the same hit definitions applied to the sound test tiles.
Comparisons: a90 and FCR of PRISM-Net minus ResNet-18 and minus VGG-11 with bootstrap 95% intervals; CAA minus frozen for each model.
Reported in the paper whatever the outcome. Script: pod_analysis.py (written now, before running).
pod_analysis.py written before running (md5 872abf64d28765abf740ce6dfeb659ac, 2026-12-23 09:20 UTC+8).
pod_analysis.py bug fix before any output (2026-12-23 09:21): a90() overflowed (math.exp) for near-zero slopes; it now compares ln a90 with ln a_max. No analysis choice changed (md5 210a1d1a9d5fcd50a7906541e46f8f8e).
R11 outcome (2026-12-23 09:22 UTC+8): 1915 defect tiles of 729 annotated test radiographs (d = 9.8-256 px, median 76), 699 sound tiles.
 Frozen models: POD nearly independent of size (slopes -0.10 to 0.22) with false-call rates of 56-87%, so a90 is not reached for 13 of 15.
 With CAA-L, POD becomes size dependent and false calls fall (PRISM-Net 59.7% -> 27.7%); PRISM-Net a90 = 117 px, a90/95 = 153 px, the
 smallest a90/95 of the fifteen models; a90 smaller than ResNet-18 by 30 px [9, 89] and VGG-11 by 31 px [9, 86]. With the decision
 layer (H2) PRISM-Net a90 = 32 px (a90/95 = 40 px) at a false-call (referral) rate of 59%, 14-17 points below ResNet-18 and VGG-11.

## R12. Whole-radiograph scanning, defect-level POD in millimetres, operating curve and a supervised-detector reference (written 2026-12-23 13:45 UTC+8, before any R12 quantity was computed)
Purpose: answer three expected NDT review points on R11: (1) sizes in pixels instead of millimetres; (2) the practical cost of the
 tile-level operating points (false calls, referrals); (3) tile classification instead of inspection of whole radiographs.
Films F: SWRD test-half radiographs whose whole 8-bit display image can be rebuilt from the native-resolution window export of the
 WeldSAGE project (role inner_validation: every window written). The raw 16-bit TIFFs are no longer on this machine. Export recipe
 (export_v31_inner_coco_stream.py, receipt of v31_inner_native896_view_v1): per-film 0.5-99.5 percentile -> 8 bit, square windows of
 side min(W,H)//2 with stride side//2 (film_windows_deduplicated), LANCZOS-resized to 896 px. Reconstruction: each window resized back
 to its original box (LANCZOS) and overlaps averaged.
Gate G1 (fidelity, decided before any scanning output): for the stored SWRD tiles of the films in F, rebuild every tile with the
 extraction recipe of swrd/extract.py (weld-polygon 1-99 percentile normalisation, 227-px window, bilinear to 80 px) from the
 reconstruction; proceed only if the median per-tile mean absolute difference to the stored tile is <= 4 grey levels and the
 argmax of PRISM-Net with CAA (5 fold models, labels not used) agrees with the stored-tile argmax for >= 90% of (tile, fold) pairs.
 Otherwise stop and report.
Scanning: 227-px windows on a 113-px grid whose centre lies inside the annotated weld region ("焊缝"); per-film normalisation as in
 extract.py; bilinear to 80 px. Conditions: frozen and CAA exactly as r9_chain.py stage "caa" (PGA-R statistics of the film from all
 its scanned tiles; reference = tiles with PGA-R p_ND >= 0.9, at least 3, else all; linear CAA to the RIAWELC ND mean/std; no AdaBN).
 Models: all fifteen (five fold models each). H2 (accept/refer) for PRISM-Net, ResNet-18 and VGG-11 with the same 200 recalibration
 draws of 25 labelled pool radiographs (stored pool tiles, CAA stage) as in R11.
Indications: targets = annotated polygons of porosity (气孔), lack of penetration (未焊透) and crack (裂纹); all other annotated
 polygons except the weld region (e.g., slag, lack of fusion, undercut, "伪缺陷") are other indications. A tile covers a target if at
 least 50% of the target area lies in the window or at least 25% of the window area is covered by the target. Hit of a target
 (fractional over fold models / recalibration draws): at least one covering tile is flagged (H1: argmax != ND; H2: not accepted as
 sound).
False calls: flagged tiles that overlap no annotated polygon of any defect class (target or other indication). False indications =
 8-connected groups of such tiles on the scan grid; reported per film and per 100 mm of weld (weld length = extent of the weld
 region along its principal axis x pixel spacing). Tile false-call rate as in R11.
Size and scale: equivalent diameter d = 2 sqrt(A/pi) of the whole target polygon. Pixel spacing s: primary 0.043 mm/px (object plane),
 from the wire IQIs on the films (ISO 19232-1 wire centreline spacing 5 mm for W4-W19; median ladder spacing 116 px measured on 143
 films of the archive with the IQI signature) and consistent within 2% with 600-dpi digitisation (0.0423 mm/px) indicated by the
 film-format pixel heights; sensitivity interval [0.0415, 0.0460] mm/px. All a90 values are reported in mm at s and at both ends.
POD model, a90, a90/95, bootstrap (2000 film-cluster resamples, rng 0) and comparisons (PRISM-Net minus ResNet-18 / VGG-11) as R11.
Film level: a film with >= 1 target is detected if any target is hit; reported with the number of false indications per film.
Operating curve (point 2): for PRISM-Net, ResNet-18 and VGG-11 with CAA, flag a tile if 1 - p_ND >= t for t on a grid 0.05..0.95;
 report defect-level POD (all sizes) against false indications per 100 mm. Commissioning operating point: t chosen as the smallest
 grid value whose tile false-call rate on the sound tiles of the 25 labelled pool radiographs is <= 10% (each of the 200 draws gives
 its own t; results averaged over draws); report POD, a90 (mm) and false indications per 100 mm at that point.
Supervised-detector reference (point 3): YOLO11l-seg of the WeldSAGE project (host 3, trained on the inner_train films of the same
 archive with all six defect classes; predictions saved for every inner_validation window). Detection = predicted mask with
 score >= 0.25 overlapping a target polygon by >= 1 px (any predicted class); false indication = predicted mask (score >= 0.25)
 overlapping no annotated polygon of any defect class, merged when masks overlap. Same POD fit. Reported as an in-domain, fully
 supervised reference (about 1,500 labelled films of the new system), not as a competitor of the label-free models.
Reported in the paper whatever the outcome. Scripts: r12_recon.py, r12_scan.py, r12_analysis.py (written before running).
r12_recon.py written before running (md5 30f0535c716da4f5e7a7aae5a7ce178d, 2026-12-23 13:44 UTC+8).
r12_scan.py written before running (md5 d8847746bae60a78af9fd2d821be2719, 2026-12-23 13:46 UTC+8).
r12_analysis.py written before running by the analysis (md5 caac5dd8f86d9e8255b5a6b57602e064, 2026-12-23 14:28 UTC+8); geometry part checked on tile annotations only before scan results were read.
r12_analysis.py output fix (post-processing only, after first run): a90 reported only when it lies inside the observed size range (otherwise 'below range', POD nearly size-independent), bootstrap percentile over resampled a90 values inside the range; no analysis choice changed (c5b2083bdd826994f4ddaee2be08f8a6).
R12 outcome (2026-12-23 15:10 UTC+8): G1 passed (470 tiles, median MAD 0.42 grey levels, argmax agreement 98.9%). 143 films, 37 m of
 weld, 45,151 windows (37,614 over defect-free weld), 733 of 839 targets covered (porosity 659, crack 53, LP 21; 0.6-20 mm, median 1.8 mm).
 PRISM-Net + CAA: defect-level POD 90.8%, a90 = 1.6 mm (a90/95 2.6 mm), 2.8 false indications per 100 mm, tile FCR 44%, 95% of films.
 Frozen: POD 96.0%, nearly size independent (a90 below range). ResNet-18 / VGG-11 + CAA: a90 = 2.3 / 2.8 mm. Accept/refer: a90 0.8 mm at
 2.2 false indications per 100 mm (tile FCR 64%). Threshold sweep: false-indication regions stay at 1.0-3.4 per 100 mm. Commissioning
 threshold from 25 labelled radiographs (median t = 0.95): POD 42%, 51% of films, tile FCR 12%. YOLO11l-seg (supervised, 1,522 films):
 POD 67.0% (a90 not reached), 0.2 false indications per 100 mm, 82% of films. R11 sizes converted to mm at 0.043 mm/px: PRISM-Net + CAA
 a90 = 5.0 mm (a90/95 6.6 mm), accept/refer 1.4 mm. Reported in the article.
 Scale note (2026-12-23): SWRD paper states film scanned with Microtek MII5000LC at 1200 dpi, 16 bit; archived image size matches 600 dpi;
 IQI ladder spacing 116 px (143 films) with ISO 19232-1 a = 5 mm for W10-W19 (Table 1, ISO 19232-1:2004) gives 0.0431 mm/px.
 The paper's statement "acquired with a digital detector" was corrected to "recorded on film and digitized with a film scanner".

## R13. Commissioned inspection of whole radiographs with few labelled radiographs (written 2026-12-23 17:05 UTC+8, before any R13 quantity was computed)
Purpose: R12 showed the practical cost of the label-free tile classifier on whole radiographs (tile FCR 44%, 2.8 false indications per
 100 mm, POD 42% at a threshold set on stored tiles). R13 evaluates the complete commissioning procedure of the article, in which a few
 labelled radiographs of the new system are available, on the same 143 scanned test films, and tests two changes motivated by R12
 before seeing any R13 result: (i) the labelled radiographs are also used as whole-weld windows (scan-aware fine-tuning), so that the
 model sees the sound weld, weld edges, markers and image quality indicators it meets when scanning; (ii) the threshold is set on
 scanned windows of labelled radiographs for an NDT operating specification instead of on stored tiles.
Labelled data: L5 (79 radiographs) and L20 (317, L5 ⊂ L20) of swrd_split.json, as in the article. Windows can only be cut where the
 native-resolution window export of the archive exists (R12): windows are cut on the 113-px grid in the weld region wherever the whole
 227-px window is covered. Window labels from the polygons: a window covers a target (porosity, LP, crack) by the R12 rule; covered
 targets -> the class of the target with the largest overlap; windows overlapping no annotated polygon of any class -> ND; others
 (partial overlap, other indications only) are not used for training.
Arms (per model, budget and fold; recipe = the article's round-2 selection: PRISM-Net C2 (L5) / C3 (L20), ResNet-18 C1, ResNet-18+PAug
 C1 (L5) / C2 (L20); raw normalised inputs as in the article):
 T: the recipe on the stored L tiles (reproduces the article's fine-tuning; weights saved);
 S: the same recipe on the stored L tiles plus the labelled scan windows of L (uniform sampling over the union).
Calibration radiographs: the 238 labelled V radiographs (disjoint from L20 and from the test half; already used in the article for recipe
 selection), scanned where covered. Operating specification: smallest threshold t on 1 - p_ND (grid 0.05..0.95 step 0.05, plus 0.97,
 0.99) whose false indications per 100 mm of weld on the calibration windows are <= 1.0 (weld length of covered windows = number of
 distinct grid columns with a scanned window x 113 px x 0.043 mm). The threshold is taken from the fold-averaged score.
Decision rules: R-raw (window flagged if its score >= t) and R-consensus (flagged if score >= t and at least one of its 8 grid
 neighbours in the same film also has score >= t; overlapping windows see the same location). Primary: R-consensus (rationale: false
 indications in R12 were mostly isolated windows). Both reported. Scores = mean over the five fold models.
Test: the 143 scanned test films of R12 (733 targets, 37 m of weld), hit, false indication and film definitions as R12; defect size in mm
 at 0.043 mm/px; POD model, a90 and a90/95 as R12 (2000 film-cluster bootstrap). Operating curves over t; POD at false-indication rates
 of 0.25, 0.5 and 1.0 per 100 mm by linear interpolation along the curve; comparison with the YOLO11l-seg reference of R12 at its own
 false-indication rate. Bootstrap CIs (films) for POD of PRISM-Net S minus T and minus ResNet-18 S at the specified operating point.
Models: PRISM-Net (primary), ResNet-18, ResNet-18+PAug; five folds each. Reported in the paper whatever the outcome.
Scripts: r13_build.py, r13_ft.py, r13_analysis.py (written before running).
r13_build.py written before running (md5 45cc10e35e97a7b1e421c3c066cd50cf, 2026-12-23 17:05 UTC+8).
r13_build.py crash fix before any output (stray empty polygon call removed; md5 d6f7ef3525323b50c8624d9050e69441).
R13 amendment (2026-12-23 17:30 UTC+8, before any fine-tuning run or R13 score was computed; only window extraction had started):
 the number of false-indication regions is not monotone in t (R12: at low t flagged windows merge into few large regions), so "the
 smallest t with <= 1.0 per 100 mm" could select a degenerate low threshold. The operating threshold is therefore the smallest grid t
 such that the false-indication rate on the calibration windows is <= 1.0 per 100 mm for t and for every larger grid value
 (high-threshold branch). The same rule is used for the operating curve (POD at 0.25, 0.5, 1.0 per 100 mm, test films; reported as
 descriptive curve points, the calibrated point remains primary). The fraction of defect-free weld windows flagged is reported with
 every operating point.
r13_ft.py written before running (md5 c6da1e1571bb38e72dcecc63466fdfa6, 2026-12-23 17:17 UTC+8).
r13_analysis.py written before any fine-tuning output existed (md5 e419d60ec97420513d6af55821f2bbb3, 2026-12-23 17:19 UTC+8).
R13 note (2026-12-23 20:30 UTC+8): window build finished at 17:33 (outputs only counts of windows, no scores). The analysis session
 that started it ended before the fine-tuning jobs were launched; jobs are now launched in screen "r13".
R13 fine-tuning finished 2026-12-24 01:03 UTC+8 (60/60, no errors); r13_analysis.py run unchanged.
R13 outcome (2026-12-24 01:40 UTC+8): calibration on 124 V films (37,545 windows, 35 m of weld). Primary (consensus rule, threshold
 from V at <= 1.0 false indications per 100 mm, high-threshold branch): PRISM-Net, 79 labelled radiographs, scan-aware (S): POD 89.6%,
 0.67 false indications per 100 mm on the test films, tile FCR 2.0%, 90% of films; tile-only (T): POD 68.8%, 0.74 per 100 mm;
 S - T = +20.9 points [14.8, 28.9]. With 317 radiographs: S 90.2% (1.08 per 100 mm), T 83.9%; S - T = +6.3 [3.2, 9.9]. Scan-aware
 commissioning gives the same result for ResNet-18 and ResNet-18+PAug (PRISM-Net S minus ResNet-18 S: +0.4 [-1.3, 2.1] at 79 radiographs,
 consensus; +1.5 [0.3, 3.2] with the raw rule). POD is nearly flat in size (0.91 at 1 mm, 0.88 at 5 mm for PRISM-Net S, 79), so a90 is
 not identifiable as a size threshold; crack POD 60%, porosity 92%, LP 86%. Along the test curve at the false-indication rate of the
 supervised YOLO11l-seg reference (0.23 per 100 mm): PRISM-Net S POD about 82% (t = 0.35-0.40) against 67.0% for YOLO.


### 2026-12-24 descriptive addition (after R12/R13 outcomes; not pre-registered)
Operating curve of the supervised YOLO11l-seg reference: detection-score threshold swept over the exported range (0.05–0.9; detections were exported with score >= 0.05), with the hit and false-indication definitions of R12 (`r12_yolo_curve.py`, `r12/yolo_curve.json`). The pre-registered operating point (score 0.25) is reproduced exactly (POD 67.0%, 0.23 false indications per 100 mm). Added so that the reference is shown as a curve, not a single point, in the operating-curve panels; no pre-registered result changes.
