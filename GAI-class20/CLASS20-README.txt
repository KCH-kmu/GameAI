Latest experiment: results/PushBall_GAIL_Push04/PushBall.onnx
Scene: Assets/Scenes/Class20PushResult.unity (Inference Only, stopped).
Training: config/pushball_gail_push04.yaml; 600044 extra steps from Preserved/BeforePush04/checkpoint.pt.
50% side approach, 30% near-behind pushing, 20% broad random; signed angular correction shaping and time penalty after alignment. No scripted steering.
Preserved original Side03 checkpoint, model, script and configuration in Preserved/BeforePush04 and original results.
Evaluation: Diagnostics/20261124-152917/rules-evaluation.json and subgroups.json.
256 paired starts: Side03 253 successes; Push04 249.
Side subset (105): pre-movement alignment 61 to 66, post-contact alignment 63.6% to 71.5%.
Global pre-movement alignment 163 to 173; post-contact alignment 63.3% to 69.8%.
249 matched successes: mean distance 11.241 to 11.178, time 5.589 to 5.776 seconds.
Tradeoff: rule adherence improved, success decreased slightly in this sample. Not a universal guarantee.
All special training/reward options OFF in evaluation and result preview.
Submission video and final packaging pending.

Recovery05 experiment completed: see CLASS20-Recovery05-REPORT.txt. Success 494/512 -> 499/512, but post-contact alignment 68.0% -> 66.1%; full combined objective not achieved. Push04 remains default. Candidate scene Class20RecoveryResult saved separately.

User preference: future additional-training runs use 1,000,000 ML-Agents steps per run (not episodes). Continue06 starts from Recovery05 with unchanged rewards and training distribution to evaluate longer training.

Continue06 completed 1,000,039 extra steps. See CLASS20-Continue06-REPORT.txt. Recovery05 -> Continue06: success 499/512 unchanged; pre-alignment 349 -> 370; post alignment 66.1% -> 67.2%. New preview Class20ContinueResult.unity; previous models/scenes preserved. Future run budget: 1,000,000 steps.

ShortRoute07 and ShortRoute08 each completed 1M extra steps. See CLASS20-ShortRoute-REPORT.txt. Route waste decreased modestly, but unnecessary looping NOT resolved; success/pre-movement alignment slightly regressed while pushing alignment improved. Candidate preview Class20ShortRoute08Result.unity; all older models/scenes retained. Future run budget remains 1,000,000 steps.

SyntheticRoute09: 30 verified scripted expert demonstrations prepared, not human or learned policy. See CLASS20-AutoDemo-REPORT.txt. Training NOT started. Existing human demos/models hashes verified unchanged. Auto recording scene Record OFF and stopped.

MixedDemo09: human55 + synthetic30 demonstrations, GAIL strength0.2,1,000,037 extra steps completed. See CLASS20-MixedDemo09-REPORT.txt. Combined768 comparison: success96.9%->94.4%, pre-alignment67.8%->75.1%, post alignment80.5%->85.6%, large wrong-way263 unchanged. Unwanted loops NOT resolved. Candidate saved separately; ShortRoute08 retained. Expert is absent from training/evaluation/results.

MixedContinue10 and AutoWeighted11 each completed1M extra steps in requested order. Auto mix approx67% synthetic/33% human, intentional2x synthetic oversampling. See CLASS20-AutoWeighted11-REPORT.txt. Same768 starts: success95.1%->88.5%->75.4%; timeouts23->76->180. New models NOT promoted; original models preserved and earlier ShortRoute08 preview restored. No further training active.

Failure audit prepared: CLASS20-FailureRecovery12-REPORT.txt. Latest180 timeouts all stationary in last5sec;105 aligned-gap. Next config pushball_gail_failurerecovery12.yaml and Class20FailureRecoveryTraining.unity ready, NOT started. Initializes preserved ShortRoute08, retains synthetic67%, lowers GAIL strength and movement costs, adds8sec no-progress terminal failure. TrainFailureRecovery must stay OFF in fair inference evaluation. Verified frozen and progressing smoke tests; no claim of learned improvement.

FailureRecovery12 completed1,000,033 new steps. See CLASS20-FailureRecovery12-RESULT.txt. Paired768: ShortRoute08 success749 ->753, prealignment536 ->595; post81.86% ->81.91%; large wrong-way258 unchanged. AutoWeighted11 timeouts180 ->7. New candidate preview Class20FailureRecovery12Result.unity, stopped; older models preserved. Remaining stalls7 and boundary failures8; detour issue unresolved. No training active.
Turn13 completed1,000,017 steps, turn penalty0.8->1.2 only. See CLASS20-Turn13-REPORT.txt. Paired768 success753->747, prealignment595->588, post81.91%->85.93%; CW658/673 unchanged, wrongCW325/333->324/333. Not promoted; FailureRecovery12 remains default. Separate Turn13 result scene saved; no training active.
CCW14 valid run CCW14b completed1,000,025 steps from FailureRecovery12; side-approach starts70%CCW (observed69.79%). Initial stale-code run excluded and restarted. Paired768: success753->750, pre595->593, post81.91%->84.90%; netCW658/673->659/673, wrongCW325/333->324/333. Bias unresolved; old model remains default. See CLASS20-CCW14-REPORT.txt; separate CCW14 result scene. No training active.
ActionBC15 completed1,000,042 steps, direct action BC with CCW2x/CW1x synthetic episodes. BC loss10.99->0.17 but paired768success753->38, boundary8->703, pre595->41, post81.91%->50.78% (eligible764->82). CW658/673->240/673 is NOT a successful fix due failures. Rejected as default; FailureRecovery12 restored/stopped. See CLASS20-ActionBC15-REPORT.txt. No further training active.

CorrectedBC16 implemented project-local episode-safe BC labels and internal3x targets. Original2,807pairs and fresh479pairs match execution within5.96e-8. Expert bilateral smoke6/6success; NOT learned-policy result. No optimizer update or training run. See CLASS20-CorrectedBC16-REPORT.txt. Existing models/SDK/source preserved, FailureRecovery12 default stopped. Future BC must use explicit train_corrected_bc16.py launcher.
BCPilot17 corrected BC short20,025-step run completed, strength0.1/decay10k, only2bufferupdates. Paired768 success753->752, pre595->598, post81.91%->82.14%, CW658/673->657/673. Stable short-run but directional improvement insufficient:1M not recommended yet. Existing baseline default restored; separate pilot preview saved. See CLASS20-BCPilot17-REPORT.txt. No further training active.
