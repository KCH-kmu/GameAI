using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

// Unity 6. All objects must be direct children of an unrotated,
// unit-scale TrainingArea. Floor: local position zero, scale one.
// Active Input Handling: Both. Manual control uses Input Manager axes.
[RequireComponent(typeof(Rigidbody))]
public class PushBallAgent : Agent
{
    public Rigidbody Ball;
    public Transform Target;
    public bool EasyStart = true;
    [Tooltip("During training, push_stage from YAML overrides ManualStage and EasyStart.")]
    public bool UseCurriculum = true;
    [Range(0, 20)] public int ManualStage = 0;
    public float MoveForce = 10f;
    public float GoalRadius = 0.75f;
    public bool EnableRuleRewards = false;
    public bool TrainSideAlignment = false;
    public bool TrainPushCorrection = false;
    public bool TrainRecovery = false;
    public bool TrainShortRoute = false;
    // Opt-in training-only recovery experiment. OFF in all previous scenes.
    public bool TrainFailureRecovery = false;
    float recoveryLastProgressTime, recoveryBestApproach;
    bool recoveryEndedForStall;
    float rfRouteCost, rfTurnCost, rfPreContactCost, rfContactCost;
    float rfProgressReward, rfSuccessReward, rfFailurePenalty, rfStallSeconds;
    void LoadRecoveryParameters()
    {
        var ep=Academy.Instance.EnvironmentParameters;
        rfRouteCost=Mathf.Max(0f,ep.GetWithDefault("rf_route_cost",0.3f));
        rfTurnCost=Mathf.Max(0f,ep.GetWithDefault("rf_turn_cost",0.8f));
        rfPreContactCost=Mathf.Max(0f,ep.GetWithDefault("rf_precontact_cost",6f));
        rfContactCost=Mathf.Max(0f,ep.GetWithDefault("rf_contact_cost",2f));
        rfProgressReward=Mathf.Max(0f,ep.GetWithDefault("rf_progress_reward",3f));
        rfSuccessReward=Mathf.Max(0f,ep.GetWithDefault("rf_success_reward",8f));
        rfFailurePenalty=Mathf.Max(0f,ep.GetWithDefault("rf_failure_penalty",3f));
        rfStallSeconds=Mathf.Max(2f,ep.GetWithDefault("rf_stall_seconds",8f));
    }
    float previousRecoveryDistance;
    bool pushTracking;
    float pushPreviousError, pushLastTime, pushErrorIntegral, pushTrackedDuration;
    bool sideAligned, sideClean;
    Vector3 sideInitialBall;
    float previousSafeDistance;
    [Tooltip("Focused behind-ball training; disable for ordinary stage-20 evaluation.")]
    public bool FocusDirectPush = false;
    public bool FocusDistanceTwo = false;
    public bool FocusShortApproach = false;
    public bool FocusHoldAlignment = false;

    Rigidbody body;
    PushBallDiagnosticProbe diagnosticProbe;
    float previousBallDistance;
    float previousSetupPotential;
    float contactDistance;
    float bestBallDistance;
    int stepsWithoutProgress;
    int stalledSteps;
    Vector3 previousAgentPosition;
    Vector3 previousBallPosition;
    float episodeStartTime;
    float episodeTravelDistance;
    float episodeAlignedLateralDistance;
    float episodeDuration;
    bool episodeStarted;
    bool episodeSucceeded;
    bool episodeFell;
    int episodeStage;
    bool episodeTimedOut;
    int episodeActionSteps;
    bool focusEpisode;
    float episodeOrbitDegrees;
    int distanceTwoAngleGroup = -1;
    float orbitAllowance;
    bool shortApproachEpisode;
    bool reachedPushPosition;
    float previousApproachError;
    float wrongWayDegrees;
    bool plus15Episode;
    bool holdStarted;
    float holdStartTime, holdLastTime, holdDuration, holdOutsideTime;
    float holdMaxError, holdErrorIntegral, holdLateralDistance;
    float holdPreviousError;

    public override void Initialize()
    {
        body = GetComponent<Rigidbody>();
        diagnosticProbe = GetComponent<PushBallDiagnosticProbe>();
        // TrainingArea is unit scale; measure the actual world-space sphere radii.
        contactDistance = SphereRadius(GetComponent<SphereCollider>())
            + SphereRadius(Ball.GetComponent<SphereCollider>());
        // Explicit timeout distinguishes real timeouts from curriculum resets.
        MaxStep = 0;
    }

    public override void OnEpisodeBegin()
    {
        var manualDemo = GetComponent<Class20ManualDemo>();
        if (manualDemo != null && manualDemo.enabled)
            manualDemo.Begin(episodeSucceeded, episodeFell || episodeTimedOut);
        if (diagnosticProbe != null && diagnosticProbe.enabled)
            diagnosticProbe.BeginEpisode(episodeSucceeded, episodeFell, episodeTimedOut);
        if (episodeStarted && (episodeSucceeded || episodeFell || episodeTimedOut))
        {
            Academy.Instance.StatsRecorder.Add("Task/SuccessRate", episodeSucceeded ? 1f : 0f);
            Academy.Instance.StatsRecorder.Add("Task/FallRate", episodeFell ? 1f : 0f);
            Academy.Instance.StatsRecorder.Add("Task/TimeoutRate", episodeTimedOut ? 1f : 0f);
            Academy.Instance.StatsRecorder.Add("Task/StalledStepFraction",
                (float)stalledSteps / Mathf.Max(1, episodeActionSteps));
            Academy.Instance.StatsRecorder.Add($"Task/Stage{episodeStage}_SuccessRate", episodeSucceeded ? 1f : 0f);
            Academy.Instance.StatsRecorder.Add("Task/EpisodeDurationSeconds", episodeDuration);
            Academy.Instance.StatsRecorder.Add("Task/EpisodeTravelDistance", episodeTravelDistance);
            Academy.Instance.StatsRecorder.Add("Task/AlignedLateralDistance", episodeAlignedLateralDistance);
            if (plus15Episode)
            {
                var stats = Academy.Instance.StatsRecorder;
                stats.Add("Hold/Plus15/SuccessRate", episodeSucceeded ? 1f : 0f);
                stats.Add("Hold/Plus15/ReachedRate", holdStarted ? 1f : 0f);
                stats.Add("Hold/Plus15/StableSuccessRate",
                    episodeSucceeded && holdStarted && holdMaxError <= 30f ? 1f : 0f);
                if (holdStarted)
                {
                    stats.Add("Hold/Plus15/PostMaxError", holdMaxError);
                    stats.Add("Hold/Plus15/PostMeanError", holdErrorIntegral / Mathf.Max(holdDuration, 0.0001f));
                    stats.Add("Hold/Plus15/PostOutside30Fraction", holdOutsideTime / Mathf.Max(holdDuration, 0.0001f));
                    stats.Add("Hold/Plus15/PostLateralDistance", holdLateralDistance);
                    if (episodeSucceeded) stats.Add("Hold/Plus15/PostSuccessSeconds", episodeDuration - holdStartTime);
                }
            }
            if (distanceTwoAngleGroup >= 0)
            {
                string group = distanceTwoAngleGroup == 0 ? "Minus30" : distanceTwoAngleGroup == 1 ? "Zero" : "Plus30";
                string prefix = "Distance2/" + group + "/";
                if (shortApproachEpisode)
                {
                    Academy.Instance.StatsRecorder.Add(prefix + "WrongWayDegrees", wrongWayDegrees);
                    Academy.Instance.StatsRecorder.Add(prefix + "ReachedPushPosition", reachedPushPosition ? 1f : 0f);
                }
                Academy.Instance.StatsRecorder.Add(prefix + "SuccessRate", episodeSucceeded ? 1f : 0f);
                Academy.Instance.StatsRecorder.Add(prefix + "DirectPushRate",
                    episodeSucceeded && episodeDuration <= 4f && episodeOrbitDegrees <= 60f ? 1f : 0f);
                Academy.Instance.StatsRecorder.Add(prefix + "OrbitDegrees", episodeOrbitDegrees);
                if (episodeSucceeded)
                {
                    Academy.Instance.StatsRecorder.Add(prefix + "SuccessSeconds", episodeDuration);
                    Academy.Instance.StatsRecorder.Add(prefix + "SuccessDistance", episodeTravelDistance);
                }
            }
            if (focusEpisode)
            {
                Academy.Instance.StatsRecorder.Add("Focus/SuccessRate", episodeSucceeded ? 1f : 0f);
                Academy.Instance.StatsRecorder.Add("Focus/DirectPushRate",
                    episodeSucceeded && episodeDuration <= 4f && episodeOrbitDegrees <= 60f ? 1f : 0f);
                Academy.Instance.StatsRecorder.Add("Focus/OrbitDegrees", episodeOrbitDegrees);
                if (episodeSucceeded)
                {
                    Academy.Instance.StatsRecorder.Add("Focus/SuccessSeconds", episodeDuration);
                    Academy.Instance.StatsRecorder.Add("Focus/SuccessDistance", episodeTravelDistance);
                }
            }
            else Academy.Instance.StatsRecorder.Add("General/SuccessRate", episodeSucceeded ? 1f : 0f);
            if (episodeSucceeded)
            {
                // Success-only metrics: compare alongside SuccessRate to avoid survivor bias.
                Academy.Instance.StatsRecorder.Add("Task/SuccessDurationSeconds", episodeDuration);
                Academy.Instance.StatsRecorder.Add("Task/SuccessTravelDistance", episodeTravelDistance);
            }
        }
        if (TrainFailureRecovery && episodeStarted)
            Academy.Instance.StatsRecorder.Add("FailureRecovery/NoProgressEnd",recoveryEndedForStall?1f:0f);
        recoveryEndedForStall=false;
        if(TrainFailureRecovery) LoadRecoveryParameters();
        episodeStarted = true;
        episodeSucceeded = false;
        episodeFell = false;
        episodeTimedOut = false;
        episodeActionSteps = 0;
        stepsWithoutProgress = 0;
        stalledSteps = 0;
        episodeStartTime = Time.fixedTime;
        episodeDuration = 0f;
        episodeOrbitDegrees = 0f;
        focusEpisode = false;
        distanceTwoAngleGroup = -1;
        orbitAllowance = 0f;
        shortApproachEpisode = false;
        reachedPushPosition = false;
        wrongWayDegrees = 0f;
        plus15Episode = false;
        holdStarted = false;
        holdStartTime = holdLastTime = holdDuration = holdOutsideTime = 0f;
        holdMaxError = holdErrorIntegral = holdLateralDistance = 0f;
        episodeTravelDistance = 0f;
        episodeAlignedLateralDistance = 0f;
        Vector3 ballPos;
        Vector3 goalPos;
        Vector3 agentPos;

        episodeStage = UseCurriculum
            ? Mathf.Clamp(Mathf.RoundToInt(Academy.Instance.EnvironmentParameters.GetWithDefault("push_stage", ManualStage)), 0, 20)
            : (EasyStart ? 0 : 20);
        Academy.Instance.StatsRecorder.Add("Task/CurriculumStage", episodeStage);
        bool randomLayout = episodeStage == 20 ||
            (episodeStage >= 17 && Random.value < (episodeStage - 16) * 0.25f);

        if (!randomLayout)
        {
            // Start behind the ball; randomize the pushing direction.
            float angle = Random.Range(0f, Mathf.PI * 2f);
            Vector3 direction = new Vector3(Mathf.Cos(angle), 0f, Mathf.Sin(angle));
            ballPos = RandomPosition(1f);
            float goalDistance = episodeStage >= 16 ? Random.Range(1.5f, 2.5f)
                : episodeStage == 15 ? Random.Range(1.5f, 2f) : 1.5f;
            goalPos = ballPos + direction * goalDistance;
            agentPos = ballPos - direction * 1.1f;
            if (episodeStage > 0)
            {
                float[] angleLimits = { 0f, 10f, 20f, 30f, 40f, 50f, 60f, 75f, 90f, 110f, 135f, 155f, 180f };
                int ringStage = Mathf.Min(episodeStage, 12);
                float maxAngle = angleLimits[ringStage];
                // Reject starts overlapping either the ball or the target.
                // Bounded retries retain the valid behind-ball fallback.
                for (int attempt = 0; attempt < 128; attempt++)
                {
                    float offset = Random.Range(-maxAngle, maxAngle);
                    float radius = episodeStage >= 14 ? Random.Range(1.1f, 1.8f)
                        : episodeStage == 13 ? Random.Range(1.1f, 1.5f) : 1.1f;
                    Vector3 candidate = ballPos - Quaternion.Euler(0f, offset, 0f) * direction * radius;
                    if (FlatDistance(candidate, goalPos) < 1.2f) continue;
                    agentPos = candidate;
                    break;
                }
            }
        }
        else
        {
            // Broader task: learn to approach from arbitrary directions.
            ballPos = RandomPosition(2f);
            do { goalPos = RandomPosition(3.5f); }
            while (FlatDistance(ballPos, goalPos) < 2f);
            do { agentPos = RandomPosition(3.5f); }
            while (FlatDistance(agentPos, ballPos) < 1.5f ||
                   FlatDistance(agentPos, goalPos) < 1.5f);
        }

        if (FocusHoldAlignment && (diagnosticProbe == null || !diagnosticProbe.enabled))
        {
            // 45% +15; 10% each +30, -30, zero; 25% random retention.
            float selection = Random.value;
            focusEpisode = selection < 0.75f;
            if (focusEpisode)
            {
                Vector3 direction = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f) * Vector3.right;
                ballPos = RandomPosition(1f);
                goalPos = ballPos + direction * Random.Range(1.5f, 2.5f);
                plus15Episode = selection < 0.45f;
                float offset;
                if (plus15Episode) offset = 15f;
                else
                {
                    distanceTwoAngleGroup = selection < 0.55f ? 2 : selection < 0.65f ? 0 : 1;
                    offset = (distanceTwoAngleGroup - 1) * 30f;
                }
                shortApproachEpisode = true;
                orbitAllowance = Mathf.Abs(offset) + 20f;
                agentPos = ballPos - Quaternion.Euler(0f, offset, 0f) * direction * 2f;
            }
        }
        else if (FocusShortApproach && (diagnosticProbe == null || !diagnosticProbe.enabled))
        {
            // 60% +30, 10% zero, 10% -30, 10% near, 10% stage-20 random.
            float selection = Random.value;
            focusEpisode = selection < 0.9f;
            if (focusEpisode)
            {
                Vector3 direction = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f) * Vector3.right;
                ballPos = RandomPosition(1f);
                goalPos = ballPos + direction * Random.Range(1.5f, 2.5f);
                float offset;
                float radius;
                if (selection < 0.8f)
                {
                    distanceTwoAngleGroup = selection < 0.6f ? 2 : selection < 0.7f ? 1 : 0;
                    offset = (distanceTwoAngleGroup - 1) * 30f;
                    radius = 2f;
                    orbitAllowance = Mathf.Abs(offset) + 20f;
                    shortApproachEpisode = true;
                }
                else
                {
                    offset = Random.Range(-30f, 30f);
                    radius = Random.Range(contactDistance + 0.1f, contactDistance + 0.5f);
                }
                agentPos = ballPos - Quaternion.Euler(0f, offset, 0f) * direction * radius;
            }
        }
        else if (FocusDistanceTwo && (diagnosticProbe == null || !diagnosticProbe.enabled))
        {
            // Constant mix: 60% exact distance-2 targets, 20% near retention,
            // 20% untouched stage-20 random layouts. No automatic advancement.
            float selection = Random.value;
            focusEpisode = selection < 0.8f;
            Academy.Instance.StatsRecorder.Add("Distance2/LayoutFraction", selection < 0.6f ? 1f : 0f);
            if (focusEpisode)
            {
                Vector3 direction = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f) * Vector3.right;
                ballPos = RandomPosition(1f);
                goalPos = ballPos + direction * Random.Range(1.5f, 2.5f);
                float offset;
                float radius;
                if (selection < 0.6f)
                {
                    distanceTwoAngleGroup = Random.Range(0, 3);
                    offset = (distanceTwoAngleGroup - 1) * 30f;
                    radius = 2f;
                    orbitAllowance = Mathf.Abs(offset) + 20f;
                }
                else
                {
                    offset = Random.Range(-30f, 30f);
                    radius = Random.Range(contactDistance + 0.1f, contactDistance + 0.5f);
                }
                agentPos = ballPos - Quaternion.Euler(0f, offset, 0f) * direction * radius;
            }
        }
        else if (FocusDirectPush && (diagnosticProbe == null || !diagnosticProbe.enabled))
        {
            int phase = Mathf.Clamp(Mathf.RoundToInt(Academy.Instance.EnvironmentParameters
                .GetWithDefault("focus_phase", 0f)), 0, 3);
            float[] focusFractions = { 0.9f, 0.8f, 0.65f, 0.5f };
            focusEpisode = Random.value < focusFractions[phase];
            Academy.Instance.StatsRecorder.Add("Focus/Phase", phase);
            Academy.Instance.StatsRecorder.Add("Focus/LayoutFraction", focusEpisode ? 1f : 0f);
            if (focusEpisode)
            {
                float angle = Random.Range(0f, 360f);
                Vector3 direction = Quaternion.Euler(0f, angle, 0f) * Vector3.right;
                ballPos = RandomPosition(1f);
                goalPos = ballPos + direction * Random.Range(1.5f, 2.5f);
                float offset = Random.Range(-15f * phase, 15f * phase);
                agentPos = ballPos - Quaternion.Euler(0f, offset, 0f) * direction
                    * Random.Range(contactDistance + 0.1f, contactDistance + 0.5f);
            }
        }
        float approachLayout = Random.value;
        if (TrainSideAlignment && approachLayout < (TrainShortRoute ? 0.6f : TrainRecovery ? 0.4f : TrainPushCorrection ? 0.5f : 0.7f))
        {
            Vector3 direction = Quaternion.Euler(0f, Random.Range(0f,360f),0f) * Vector3.right;
            ballPos = RandomPosition(0.7f);
            goalPos = ballPos + direction * Random.Range(2.5f,3.2f);
            // Positive Unity Y offset requires counterclockwise approach in XZ top view.
            // Default 0.5 preserves all previous scenes; only opt-in training reads YAML.
            float ccwFraction = TrainFailureRecovery ? Mathf.Clamp01(Academy.Instance.EnvironmentParameters.GetWithDefault("approach_ccw_fraction",0.5f)) : 0.5f;
            float angle = (TrainShortRoute ? Random.Range(15f,150f) : Random.Range(60f,120f)) * (Random.value < 1f-ccwFraction ? -1f : 1f);
            if (TrainFailureRecovery) Academy.Instance.StatsRecorder.Add("Approach/CounterclockwiseStartFraction", angle>0f ? 1f : 0f);
            agentPos = ballPos - Quaternion.Euler(0f,angle,0f) * direction * Random.Range(1.6f,2.5f);
        }
        else if (TrainPushCorrection && approachLayout < (TrainShortRoute ? 0.75f : TrainRecovery ? 0.6f : 0.8f))
        {
            Vector3 direction = Quaternion.Euler(0f,Random.Range(0f,360f),0f)*Vector3.right;
            ballPos=RandomPosition(0.7f);
            goalPos=ballPos+direction*Random.Range(2.5f,3.2f);
            agentPos=ballPos-Quaternion.Euler(0f,Random.Range(-25f,25f),0f)*direction*Random.Range(contactDistance+0.15f,contactDistance+0.5f);
        }
        else if(TrainRecovery && approachLayout<(TrainShortRoute ? 0.9f : 0.8f))
        {
            // Generalized long pushes and near-ball recovery, not evaluation seeds.
            for(int attempt=0;attempt<128;attempt++)
            {
                Vector3 candidateBall=RandomPosition(1.8f);
                Vector3 direction=Quaternion.Euler(0f,Random.Range(0f,360f),0f)*Vector3.right;
                Vector3 candidateGoal=candidateBall+direction*Random.Range(3.5f,6f);
                if(Mathf.Abs(candidateGoal.x)>3.5f || Mathf.Abs(candidateGoal.z)>3.5f) continue;
                float offset=Random.Range(25f,100f)*(Random.value<0.5f ? -1f:1f);
                ballPos=candidateBall;goalPos=candidateGoal;
                agentPos=ballPos-Quaternion.Euler(0f,offset,0f)*direction*Random.Range(contactDistance+0.1f,contactDistance+0.5f);
                break;
            }
        }
        if (diagnosticProbe != null && diagnosticProbe.enabled)
            diagnosticProbe.GetLayout(out agentPos, out ballPos, out goalPos);
        if (manualDemo != null && manualDemo.enabled)
            manualDemo.GetLayout(out agentPos, out ballPos, out goalPos);
        var autoDemo = GetComponent<Class20AutoDemo>();
        if (autoDemo != null && autoDemo.enabled) autoDemo.GetLayout(out agentPos, out ballPos, out goalPos);
        ResetBody(body, agentPos);
        ResetBody(Ball, ballPos);
        Target.localPosition = new Vector3(goalPos.x, 0.05f, goalPos.z);
        // Every episode must expose the reset pose to its very first observation.
        body.transform.localPosition = agentPos;
        Ball.transform.localPosition = ballPos;
        Physics.SyncTransforms();
        // Reset baselines AFTER teleporting; respawn distance is never charged.
        previousAgentPosition = agentPos;
        previousBallPosition = ballPos;
        previousBallDistance = FlatDistance(ballPos, goalPos);
        bestBallDistance = previousBallDistance;
        previousSetupPotential = SetupPotential(agentPos, ballPos, Target.localPosition);
        previousApproachError = ApproachError(agentPos, ballPos, Target.localPosition);
        sideAligned = false;
        sideClean = true;
        sideInitialBall = ballPos;
        previousSafeDistance = SafeApproachDistance(agentPos, ballPos, Target.localPosition);
        previousRecoveryDistance=previousSafeDistance;
        recoveryBestApproach=previousSafeDistance;
        recoveryLastProgressTime=Time.fixedTime;
        pushTracking=false;
        pushErrorIntegral=0f;
        pushTrackedDuration=0f;
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        // Five Vector2 values = 10 scalar observations.
        sensor.AddObservation(XZ(transform.localPosition) / 5f);
        sensor.AddObservation(XZ(Ball.transform.localPosition - transform.localPosition) / 5f);
        sensor.AddObservation(XZ(Target.localPosition - Ball.transform.localPosition) / 5f);
        sensor.AddObservation(XZ(body.linearVelocity) / 5f);
        sensor.AddObservation(XZ(Ball.linearVelocity) / 5f);
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        episodeActionSteps++;
        Vector3 agentPos = transform.localPosition;
        Vector3 ballPos = Ball.transform.localPosition;
        if (TrainShortRoute && !sideAligned) RecordShortRoute(agentPos);
        if (TrainSideAlignment) RecordSideApproach(agentPos, ballPos);
        if (TrainPushCorrection && sideAligned) RecordPushCorrection(agentPos, ballPos);
        if(TrainRecovery)
        {
            float recoveryDistance=SafeApproachDistance(agentPos,ballPos,Target.localPosition);
            if(sideAligned) AddReward(0.3f*(previousRecoveryDistance-recoveryDistance));
            previousRecoveryDistance=recoveryDistance;
            // Penalize lost time and outward movement near edges, not corrections.
            AddReward(-0.0015f);
            Vector2 delta=XZ(agentPos-previousAgentPosition);
            float outwardX=Mathf.Max(0f,delta.x*Mathf.Sign(previousAgentPosition.x));
            float outwardZ=Mathf.Max(0f,delta.y*Mathf.Sign(previousAgentPosition.z));
            AddReward(-0.5f*(Mathf.InverseLerp(4f,5f,Mathf.Abs(previousAgentPosition.x))*outwardX
                +Mathf.InverseLerp(4f,5f,Mathf.Abs(previousAgentPosition.z))*outwardZ));
        }
        if (EnableRuleRewards) RecordRuleCost(agentPos, ballPos);
        RecordMovementCost(agentPos, ballPos);
        if (shortApproachEpisode && !reachedPushPosition)
        {
            float error = ApproachError(agentPos, ballPos, Target.localPosition);
            float change = previousApproachError - error;
            // Signed potential progress plus extra cost for taking the long direction.
            // A closed angular round trip cannot yield positive shaping reward.
            AddReward(0.5f * change * Mathf.Deg2Rad);
            float away = Mathf.Max(0f, -change);
            AddReward(-0.75f * away * Mathf.Deg2Rad);
            wrongWayDegrees += away;
            previousApproachError = error;
            // Stop approach shaping once aligned at contact; leave pushing to the policy.
            reachedPushPosition = error <= 10f
                && FlatDistance(agentPos, ballPos) <= contactDistance + 0.15f;
        }

        if (plus15Episode && reachedPushPosition) RecordHoldAlignment(agentPos, ballPos);

        if (agentPos.y < -0.5f || ballPos.y < -0.5f ||
            Mathf.Abs(agentPos.x) > 5.5f || Mathf.Abs(agentPos.z) > 5.5f ||
            Mathf.Abs(ballPos.x) > 5.5f || Mathf.Abs(ballPos.z) > 5.5f)
        {
            episodeFell = true;
            AddReward(-1f);
            EndEpisode();
            return;
        }

        float ballDistance = FlatDistance(ballPos, Target.localPosition);
        if (ballDistance < GoalRadius)
        {
            episodeSucceeded = true;
            AddReward(TrainFailureRecovery ? rfSuccessReward : 5f);
            if (TrainSideAlignment && sideAligned && sideClean) AddReward(3f);
            if (TrainPushCorrection && pushTrackedDuration>0f)
                AddReward(2f*Mathf.Clamp01((45f-pushErrorIntegral/pushTrackedDuration)/30f));
            // Bounded terminal bonus, never paid simply for remaining behind the ball.
            if (focusEpisode) AddReward(Mathf.Clamp01(1f - episodeDuration / 4f));
            // One terminal bonus only: holding still or never reaching earns nothing.
            if (plus15Episode && holdStarted)
                AddReward(1.5f * Mathf.Clamp01((45f - holdMaxError) / 30f)
                    * Mathf.Clamp01(1f - (episodeDuration - holdStartTime) / 5f));
            EndEpisode();
            return;
        }

        if (episodeActionSteps >= 2500)
        {
            episodeTimedOut = true;
            if(TrainFailureRecovery) { AddReward(-rfFailurePenalty); EndEpisode(); }
            else { if(TrainRecovery) AddReward(-1f); EpisodeInterrupted(); }
            return;
        }

        // Signed progress: retreat subtracts the corresponding approach bonus.
        float setupPotential = SetupPotential(agentPos, ballPos, Target.localPosition);
        // Actual ball progress dominates positioning. Retreat has equal cost.
        AddReward((TrainFailureRecovery ? rfProgressReward : 2f) * (previousBallDistance - ballDistance));
        // Bounded signed progress, not a recurring reward for standing behind the ball.
        // Returning to the same state cancels this shaping reward.
        if (!TrainSideAlignment || sideAligned)
            AddReward((EnableRuleRewards ? 1f : 0.15f) * (setupPotential - previousSetupPotential));
        previousBallDistance = ballDistance;
        previousSetupPotential = setupPotential;

        // Do not reward mere contact, force input, or speed (these can be farmed).
        // Allow repositioning, then penalize lingering near a stationary ball.
        if (ballDistance < bestBallDistance - 0.05f)
        {
            bestBallDistance = ballDistance;
            stepsWithoutProgress = 0;
            if(TrainFailureRecovery)
            {
                recoveryLastProgressTime=Time.fixedTime;
                recoveryBestApproach=SafeApproachDistance(agentPos,ballPos,Target.localPosition);
            }
        }
        else stepsWithoutProgress++;
        if(TrainFailureRecovery)
        {
            // Necessary safe approach counts as progress, so distant starts are not
            // punished simply because the ball has not moved yet. No reward for speed.
            float approach=SafeApproachDistance(agentPos,ballPos,Target.localPosition);
            if(approach < recoveryBestApproach-0.05f)
            {
                recoveryBestApproach=approach;
                recoveryLastProgressTime=Time.fixedTime;
            }
            if(Time.fixedTime-recoveryLastProgressTime >= rfStallSeconds)
            {
                episodeTimedOut=true;
                recoveryEndedForStall=true;
                AddReward(-rfFailurePenalty);
                EndEpisode(); // A defined task failure, not time-limit bootstrapping.
                return;
            }
        }
        bool stalled = stepsWithoutProgress >= 150
            && FlatDistance(agentPos, ballPos) < contactDistance + 0.75f
            && XZ(Ball.linearVelocity).sqrMagnitude < 0.01f;
        if (stalled)
        {
            AddReward(-0.001f);
            stalledSteps++;
        }
        AddReward(-0.0005f);
        Vector3 velocity = body.linearVelocity;
        Vector2 horizontal = Vector2.ClampMagnitude(XZ(velocity), 3f);
        body.linearVelocity = new Vector3(horizontal.x, velocity.y, horizontal.y);
        var a = actions.ContinuousActions;
        Vector3 force = new Vector3(Mathf.Clamp(a[0], -1f, 1f), 0f,
                                    Mathf.Clamp(a[1], -1f, 1f));
        if (diagnosticProbe != null && diagnosticProbe.enabled)
            diagnosticProbe.Record(agentPos, ballPos, Target.localPosition, velocity,
                Ball.linearVelocity, a[0], a[1], force * MoveForce, episodeActionSteps);
        body.AddForce(force * MoveForce);
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.ContinuousActions;
        var autoDemo = GetComponent<Class20AutoDemo>();
        if (autoDemo != null && autoDemo.enabled) { Vector2 command=autoDemo.Command(); a[0]=command.x; a[1]=command.y; return; }
        a[0] = Input.GetAxisRaw("Horizontal");
        a[1] = Input.GetAxisRaw("Vertical");
    }

    // Shortest path to a behind-ball staging point outside an exclusion circle.
    // This shapes rewards only; the learned policy still supplies all actions.
    float SafeApproachDistance(Vector3 agentPos, Vector3 ballPos, Vector3 goalPos)
    {
        Vector2 a = XZ(agentPos-ballPos);
        Vector2 behind = -XZ(goalPos-ballPos).normalized;
        float radius = contactDistance + 0.25f;
        float r = a.magnitude;
        float theta = Vector2.Angle(a,behind) * Mathf.Deg2Rad;
        if (r <= radius) return radius-r + radius*theta;
        float tangentAngle = Mathf.Acos(radius/r);
        if (theta <= tangentAngle) return (a-behind*radius).magnitude;
        return Mathf.Sqrt(r*r-radius*radius) + radius*(theta-tangentAngle);
    }

    // Charge wasted route length before first alignment. Freeze the ball reference
    // for each transition so ball motion cannot masquerade as route improvement.
    // Shortest collision-free progress cancels travel cost; loops cost distance.
    // No action override, occupancy penalty, or chosen clockwise preference.
    void RecordShortRoute(Vector3 agentPos)
    {
        Vector3 anchor = previousBallPosition;
        Vector3 goal = Target.localPosition;
        float oldDistance = SafeApproachDistance(previousAgentPosition, anchor, goal);
        float newDistance = SafeApproachDistance(agentPos, anchor, goal);
        float travel = FlatDistance(previousAgentPosition, agentPos);
        float wasted = Mathf.Max(0f, travel + newDistance - oldDistance);
        float oldError = ApproachError(previousAgentPosition, anchor, goal);
        float newError = ApproachError(agentPos, anchor, goal);
        float widening = Mathf.Max(0f, newError - oldError) * Mathf.Deg2Rad;
        AddReward(-(TrainFailureRecovery ? rfRouteCost : 1f) * wasted - (TrainFailureRecovery ? rfTurnCost : 3f) * widening);
    }

    void RecordSideApproach(Vector3 agentPos, Vector3 ballPos)
    {
        if (sideAligned) return;
        if (FlatDistance(ballPos,sideInitialBall)>0.1f) sideClean=false;
        float distance=SafeApproachDistance(agentPos,ballPos,Target.localPosition);
        AddReward(0.7f*(previousSafeDistance-distance));
        previousSafeDistance=distance;
        float error=ApproachError(previousAgentPosition,previousBallPosition,Target.localPosition);
        AddReward(-(TrainFailureRecovery ? rfPreContactCost : 10f) * XZ(ballPos-previousBallPosition).magnitude * Mathf.InverseLerp(15f,45f,error));
        if (ApproachError(agentPos,ballPos,Target.localPosition)<=15f && FlatDistance(agentPos,ballPos)<=contactDistance+0.4f)
        {
            sideAligned=true;
            if(sideClean) AddReward(1f);
            previousSetupPotential=SetupPotential(agentPos,ballPos,Target.localPosition);
        }
    }

    void RecordPushCorrection(Vector3 agentPos, Vector3 ballPos)
    {
        float error=ApproachError(agentPos,ballPos,Target.localPosition);
        if (!pushTracking)
        {
            pushTracking=true;pushPreviousError=error;pushLastTime=Time.fixedTime;return;
        }
        float dt=Mathf.Max(0f,Time.fixedTime-pushLastTime);
        float improvement=pushPreviousError-error;
        // Signed potential: a closed left/right cycle cannot earn net reward.
        AddReward(0.015f*improvement);
        AddReward(-0.4f*Mathf.InverseLerp(15f,60f,error)*dt);
        Vector2 relativeMove=XZ(agentPos-previousAgentPosition)-XZ(ballPos-previousBallPosition);
        Vector2 direction=XZ(Target.localPosition-previousBallPosition).normalized;
        float sideways=Mathf.Abs(relativeMove.x*direction.y-relativeMove.y*direction.x);
        // Permit sideways movement when it actually corrects alignment.
        if(improvement<=0f) AddReward(-0.35f*sideways);
        pushErrorIntegral+=error*dt;pushTrackedDuration+=dt;
        pushPreviousError=error;pushLastTime=Time.fixedTime;
    }

    // Reward shaping only: no steering, force override, or teleportation.
    // Charge displacement, not occupancy; standing still never earns reward.
    void RecordRuleCost(Vector3 agentPos, Vector3 ballPos)
    {
        Vector2 ballMove = XZ(ballPos - previousBallPosition);
        Vector2 agentMove = XZ(agentPos - previousAgentPosition);
        Vector2 goalDir = XZ(Target.localPosition - previousBallPosition).normalized;
        float error = ApproachError(previousAgentPosition, previousBallPosition, Target.localPosition);
        float misaligned = Mathf.InverseLerp(15f, 75f, error);
        // Prevent contact from the front or side from being profitable.
        AddReward(-(TrainFailureRecovery ? rfContactCost : 4f) * ballMove.magnitude * misaligned);
        float sidewaysBall = Mathf.Abs(ballMove.x * goalDir.y - ballMove.y * goalDir.x);
        AddReward(-0.8f * sidewaysBall);
        // Approach from either side is permitted. Only near contact is lateral
        // motion penalized; use a smooth gate to allow necessary corrections.
        float near = 1f - Mathf.InverseLerp(contactDistance + 0.1f,
            contactDistance + 0.6f, FlatDistance(previousAgentPosition, previousBallPosition));
        float behind = 1f - Mathf.InverseLerp(30f, 60f, error);
        float sidewaysAgent = Mathf.Abs(agentMove.x * goalDir.y - agentMove.y * goalDir.x);
        AddReward(-0.25f * near * behind * sidewaysAgent);
        AddReward(-0.03f * agentMove.magnitude);
    }

    void RecordMovementCost(Vector3 agentPos, Vector3 ballPos)
    {
        // Actual horizontal displacement, including the terminal movement.
        // Fixed simulation time is independent of training timeScale / wall clock.
        Vector2 displacement = XZ(agentPos - previousAgentPosition);
        float distance = displacement.magnitude;
        episodeDuration = Mathf.Max(0f, Time.fixedTime - episodeStartTime);
        episodeTravelDistance += distance;
        AddReward(-(focusEpisode ? 0.06f : 0.03f) * distance);
        Vector2 oldOffset = XZ(previousAgentPosition - previousBallPosition);
        Vector2 newOffset = XZ(agentPos - ballPos);
        if (oldOffset.sqrMagnitude > 0.0001f && newOffset.sqrMagnitude > 0.0001f)
        {
            float previousExcess = Mathf.Max(0f, episodeOrbitDegrees - orbitAllowance);
            episodeOrbitDegrees += Mathf.Abs(Vector2.SignedAngle(oldOffset, newOffset));
            if (distanceTwoAngleGroup >= 0)
            {
                // Permit the necessary initial angular correction + 20 degrees.
                // Charge only NEW excess rotation; no recurring stationary penalty.
                float excess = Mathf.Max(0f, episodeOrbitDegrees - orbitAllowance);
                AddReward(-0.25f * (excess - previousExcess) * Mathf.Deg2Rad);
            }
        }

        Vector2 goalDirection = XZ(Target.localPosition - previousBallPosition).normalized;
        Vector2 agentToBall = XZ(previousBallPosition - previousAgentPosition);
        float alignment = Vector2.Dot(agentToBall.normalized, goalDirection);
        // Only near the ball AND within 30 degrees behind it.
        // No lateral penalty during the necessary approach around the front/sides.
        float alignmentWeight = Mathf.InverseLerp(0.8660254f, 1f, alignment);
        float proximityWeight = 1f - Mathf.InverseLerp(contactDistance + 0.25f,
            contactDistance + 0.75f, agentToBall.magnitude);
        float lateralDistance = Mathf.Abs(displacement.x * goalDirection.y
            - displacement.y * goalDirection.x);
        float weightedLateralDistance = lateralDistance * alignmentWeight * proximityWeight;
        episodeAlignedLateralDistance += weightedLateralDistance;
        AddReward(-(focusEpisode ? 0.4f : 0.08f) * weightedLateralDistance);
        previousAgentPosition = agentPos;
        previousBallPosition = ballPos;
    }

    void RecordHoldAlignment(Vector3 agentPos, Vector3 ballPos)
    {
        float error = ApproachError(agentPos, ballPos, Target.localPosition);
        if (!holdStarted)
        {
            holdStarted = true;
            holdStartTime = episodeDuration;
            holdLastTime = Time.fixedTime;
            holdMaxError = error;
            holdPreviousError = error;
            return;
        }
        float dt = Mathf.Max(0f, Time.fixedTime - holdLastTime);
        holdLastTime = Time.fixedTime;
        holdDuration += dt;
        holdMaxError = Mathf.Max(holdMaxError, error);
        holdErrorIntegral += error * dt;
        if (error > 30f) holdOutsideTime += dt;
        Vector2 goalDirection = XZ(Target.localPosition - ballPos).normalized;
        Vector2 relativeVelocity = XZ(body.linearVelocity - Ball.linearVelocity);
        float sideways = Mathf.Abs(relativeVelocity.x * goalDirection.y - relativeVelocity.y * goalDirection.x);
        float near = 1f - Mathf.InverseLerp(contactDistance + 0.25f,
            contactDistance + 0.75f, FlatDistance(agentPos, ballPos));
        float lateralDistance = sideways * dt * near;
        holdLateralDistance += lateralDistance;
        // Goal-relative alignment, not accumulated orbit around a moving ball.
        // Keep small corrections free; no positive reward for waiting in alignment.
        // Once reached, charge sideways motion even if the agent escapes the near gate.
        // Signed angular progress cancels on a round trip; widening adds a cost.
        float widening = Mathf.Max(0f, error - holdPreviousError);
        AddReward(0.5f * (holdPreviousError - error) * Mathf.Deg2Rad);
        AddReward(-0.75f * widening * Mathf.Deg2Rad);
        holdPreviousError = error;
        AddReward(-0.45f * sideways * dt);
        AddReward(-0.15f * Mathf.Clamp01((error - 10f) / 35f) * dt);
        // Waiting at perfect alignment still costs time; real ball progress remains rewarded.
        AddReward(-0.08f * dt);
    }

    static float ApproachError(Vector3 agentPos, Vector3 ballPos, Vector3 goalPos)
    {
        return Vector2.Angle(XZ(agentPos - ballPos), XZ(ballPos - goalPos));
    }

    float SetupPotential(Vector3 agentPos, Vector3 ballPos, Vector3 goalPos)
    {
        Vector2 toGoal = XZ(goalPos - ballPos);
        if (toGoal.sqrMagnitude < 0.000001f) return 0f;
        // A virtual reward target slightly inside contact, NOT a teleport position.
        // At physical contact the gradient still encourages pressing into the ball.
        // Physics prevents overlap; only the learned action applies force.
        Vector2 setupPoint = XZ(ballPos) - toGoal.normalized * (contactDistance * 0.85f);
        float distance = Vector2.Distance(XZ(agentPos), setupPoint);
        return 1f / (1f + distance);
    }

    static float SphereRadius(SphereCollider sphere)
    {
        Vector3 scale = sphere.transform.lossyScale;
        return sphere.radius * Mathf.Max(Mathf.Abs(scale.x),
            Mathf.Max(Mathf.Abs(scale.y), Mathf.Abs(scale.z)));
    }

    static Vector3 RandomPosition(float range)
    {
        return new Vector3(Random.Range(-range, range), 0.5f,
                           Random.Range(-range, range));
    }

    static void ResetBody(Rigidbody rb, Vector3 localPosition)
    {
        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        Transform parent = rb.transform.parent;
        rb.position = parent != null ? parent.TransformPoint(localPosition) : localPosition;
        rb.rotation = Quaternion.identity;
        rb.WakeUp();
    }

    static Vector2 XZ(Vector3 v) => new Vector2(v.x, v.z);
    static float FlatDistance(Vector3 a, Vector3 b) => Vector2.Distance(XZ(a), XZ(b));
}
