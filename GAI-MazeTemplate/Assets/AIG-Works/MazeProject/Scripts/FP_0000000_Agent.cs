using System;
using System.Collections.Generic;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

[RequireComponent(typeof(Rigidbody))]
public class FP_0000000_Agent : Agent
{
    public const int VectorObservationCount = 14;
    public int ForcedSpawnIndex = -1;
    public bool OmitVelocityForImitation = false;
    public bool RetrySameSpawnAfterObstacle = true;
    [Tooltip("Optional: zero-based SpawnPoints indices sampled with focusSpawnChance; otherwise uniform.")]
    [SerializeField] private int[] focusSpawnIndices = new int[0];
    [SerializeField, Range(0f, 1f)] private float focusSpawnChance = 0f;
    [Header("Movement")]
    [SerializeField, Min(0.1f)] private float moveSpeed = 6f;

    [Header("Environment (automatically found in the template)")]
    [SerializeField] private Transform spawnPoints;
    [SerializeField] private Transform goal;
    [SerializeField] private Collider ground;
    [SerializeField, Min(0f)] private float spawnHeightOffset = 0.55f;
    [SerializeField, Min(0.1f)] private float fallDistance = 5f;
    [SerializeField, Min(1f)] private float observationDistance = 60f;
    [SerializeField, Min(0.1f)] private float floorProbeDistance = 1.5f;

    [Header("Rewards")]
    [SerializeField] private bool useStageRewards = true;
    [SerializeField] private bool fourStageRewards = false;
    private MazeStageReward stageReward;
    public float StageRewardTotal => stageReward == null ? 0f : stageReward.TotalReward;
    public int HighestStage => stageReward == null ? 0 : stageReward.HighestRegion;
    [SerializeField] private float goalReward = 1f;
    [SerializeField] private float fallReward = -1f;
    [SerializeField] private float obstacleReward = -0.5f;
    [SerializeField] private float timePenaltyPerSecond = -0.005f;
    [Tooltip("Simulation seconds per episode. Zero disables the time limit.")]
    [SerializeField, Min(0f)] private float episodeTimeLimitSeconds = 0f;
    [SerializeField] private float timeoutReward = -1f;
    [SerializeField] private bool normalizeTimeByStart = false;
    [SerializeField] private float[] startTimeReferenceSeconds = new float[0];
    [SerializeField] private float medianTimeReferenceSeconds = 1f;
    [SerializeField] private float wallContactPenalty = -0.005f;
    [SerializeField, Min(0f)] private float newCellReward = 0.002f;
    [SerializeField, Min(0f)] private float maxExplorationReward = 0.2f;
    [SerializeField] private bool useExplorationRewards = false;
    [SerializeField] private float stationaryPenalty = -0.002f;
    [Tooltip("Reward only: +k per metre of static-wall shortest-path distance gained toward the goal, -k when moving away. Never observed or used for movement.")]
    [SerializeField] private bool useRouteProgressReward = false;
    [SerializeField, Min(0f)] private float routeProgressPerMeter = 0.02f;
    private MazeRouteReward routeReward;
    private float lastRouteDistance = -1f;
    public float RouteProgressTotal { get; private set; }
    private Vector3 stationaryAnchor;
    private float stationarySeconds;
    private float nextStationaryPenalty;
    public int VisitedCellCount => visitedCells.Count;
    public int StationaryPenaltyCount { get; private set; }

    [Header("Play session status")]
    [SerializeField] private int currentSpawnIndex = -1;
    [SerializeField] private int goalsReached;
    [SerializeField] private int falls;
    [SerializeField] private int obstacleHits;
    [SerializeField] private int timeouts;
    [SerializeField] private string lastOutcome = "Not started";
    [SerializeField] private int lastCompletedSpawnIndex = -1;
    [SerializeField] private float lastEpisodeSeconds;

    private Rigidbody body;
    private Transform obstacles;
    private bool episodeEnding;
    private bool episodeStarted;
    private bool outcomeRecorded;
    private float episodeSeconds;
    private float episodeTimePenalty;
    private float explorationPaid;
    private float nextWallPenaltyTime;
    private readonly HashSet<Vector2Int> visitedCells = new HashSet<Vector2Int>();

    public int CurrentSpawnIndex => currentSpawnIndex;
    public int GoalsReached => goalsReached;
    public int Falls => falls;
    public int ObstacleHits => obstacleHits;
    public int Timeouts => timeouts;
    public string LastOutcome => lastOutcome;
    public int LastCompletedSpawnIndex => lastCompletedSpawnIndex;
    public float LastEpisodeSeconds => lastEpisodeSeconds;
    public float LastTerminalReward { get; private set; }
    public float LastEpisodeTimePenalty { get; private set; }
    public float LastEpisodeTotalReward { get; private set; }
    public Vector3 LastEpisodePosition { get; private set; }
    // Optional diagnostics component exists only in isolated recording scenes.
    public bool HoldTerminalForDiagnostics { get; set; }
    public float DiagnosticEpisodeSeconds => episodeSeconds;
    public void BeginDiagnosticRecovery()
    {
        if (!HoldTerminalForDiagnostics || GetComponent<MazeFailureCapture>() == null ||
            GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().BehaviorType != Unity.MLAgents.Policies.BehaviorType.HeuristicOnly)
            throw new InvalidOperationException("Recovery handoff requires an isolated heuristic recording scene.");
        episodeEnding=false;outcomeRecorded=false;episodeSeconds=0;episodeTimePenalty=0;
        stationaryAnchor=body.position;stationarySeconds=0;nextStationaryPenalty=2;
    }
    public float CurrentTimeReferenceSeconds => startTimeReferenceSeconds != null && currentSpawnIndex >= 0 && currentSpawnIndex < startTimeReferenceSeconds.Length ? startTimeReferenceSeconds[currentSpawnIndex] : 0f;

    public override void Initialize()
    {
        body = GetComponent<Rigidbody>();
        var recorderTeacher = GetComponent<MazeDemonstrationTeacher>();
        if(recorderTeacher != null && recorderTeacher.enabled && GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().BehaviorType != Unity.MLAgents.Policies.BehaviorType.HeuristicOnly)
            throw new InvalidOperationException("Demonstration teacher is allowed only in HeuristicOnly recording mode.");
        Transform environment = transform.parent;
        if (environment != null)
        {
            if (spawnPoints == null) spawnPoints = environment.Find("SpawnPoints");
            if (goal == null) goal = environment.Find("Goal");
            obstacles = environment.Find("Obstacles");
            if (ground == null)
            {
                Transform floor = environment.Find("Maze/Ground");
                if (floor != null) ground = floor.GetComponent<Collider>();
            }
        }
        if (spawnPoints == null || spawnPoints.childCount != 8 || goal == null || ground == null)
            throw new InvalidOperationException(
                "Maze Agent requires Goal, Maze/Ground and exactly 8 children under SpawnPoints in its Environment.");

        body.useGravity = true;
        if (useStageRewards) stageReward = new MazeStageReward(environment, ground, fourStageRewards);
        if (useRouteProgressReward) routeReward = new MazeRouteReward(environment, ground, goal);
        body.isKinematic = false;
        body.constraints = RigidbodyConstraints.FreezeRotation;
        body.interpolation = RigidbodyInterpolation.Interpolate;
        body.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
    }

    public override void OnEpisodeBegin()
    {
        // ML-Agents resets automatically at MaxStep. Keep timeout metrics separate
        // from successful episodes, falls and obstacle contacts.
        if (episodeStarted && !outcomeRecorded && episodeSeconds > 0f)
        {
            timeouts++;
            RecordOutcome("Timeout");
        }
        bool retry = RetrySameSpawnAfterObstacle && outcomeRecorded && lastOutcome == "Obstacle" && currentSpawnIndex >= 0;
        currentSpawnIndex = ForcedSpawnIndex >= 0 ? ForcedSpawnIndex : (retry ? currentSpawnIndex : PickSpawnIndex());
        Transform spawn = spawnPoints.GetChild(currentSpawnIndex);
        Vector3 position = spawn.position + Vector3.up * spawnHeightOffset;
        body.linearVelocity = Vector3.zero;
        body.angularVelocity = Vector3.zero;
        body.position = position;
        body.rotation = spawn.rotation;
        transform.SetPositionAndRotation(position, spawn.rotation);
        body.WakeUp();
        episodeEnding = false;
        episodeStarted = true;
        outcomeRecorded = false;
        episodeSeconds = 0f;
        episodeTimePenalty = 0f;
        explorationPaid = 0f;
        nextWallPenaltyTime = 0f;
        visitedCells.Clear();
        visitedCells.Add(GetCell(position));
        stationaryAnchor = position;
        stationarySeconds = 0f;
        nextStationaryPenalty = 2f;
        StationaryPenaltyCount = 0;
        if (stageReward != null) stageReward.Reset(position);
        RouteProgressTotal = 0f;
        lastRouteDistance = routeReward != null ? routeReward.Distance(position) : -1f;
        var teacher=GetComponent<MazeDemonstrationTeacher>();
        if(teacher!=null && teacher.enabled)teacher.BeginRoute(position);
        var memory=GetComponent<MazeExplorationMemory>();if(memory!=null&&memory.enabled)memory.ResetMemory();
        var lifecycle=GetComponent<MazeRecoveryLifecycle>();if(lifecycle!=null&&lifecycle.enabled)lifecycle.ResetMode();
        if (lastOutcome == "Not started") lastOutcome = "Started";
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        // Relative coordinates make observations identical in translated training copies.
        Vector3 toGoal = goal.position - body.position;
        Vector3 localPosition = body.position - ground.bounds.center;
        sensor.AddObservation(toGoal.x / observationDistance);
        sensor.AddObservation(toGoal.z / observationDistance);
        sensor.AddObservation(localPosition.x / (observationDistance * 0.5f));
        sensor.AddObservation(localPosition.z / (observationDistance * 0.5f));
        sensor.AddObservation(OmitVelocityForImitation ? 0f : body.linearVelocity.x / moveSpeed);
        sensor.AddObservation(OmitVelocityForImitation ? 0f : body.linearVelocity.z / moveSpeed);

        // Eight downward probes distinguish safe floor from platform edges.
        // Query the floor collider directly so walls/obstacles cannot masquerade as floor.
        for (int i = 0; i < 8; i++)
        {
            float angle = i * Mathf.PI * 0.25f;
            Vector3 origin = body.position + Vector3.up
                + new Vector3(Mathf.Cos(angle), 0f, Mathf.Sin(angle)) * floorProbeDistance;
            RaycastHit hit;
            sensor.AddObservation(ground.Raycast(new Ray(origin, Vector3.down), out hit, 4f) ? 1f : 0f);
        }
        var memory=GetComponent<MazeExplorationMemory>();if(memory!=null&&memory.enabled)memory.Append(sensor,ground);
        var lifecycle=GetComponent<MazeRecoveryLifecycle>();if(lifecycle!=null&&lifecycle.enabled)lifecycle.Observe(sensor);
        // The configured 360-degree ray sensor adds wall/obstacle/goal observations separately.
        var capture=GetComponent<MazeFailureCapture>();
        if(capture!=null && capture.enabled)capture.ObservationCollected();
        var matched=GetComponent<MazeMatchedRecovery>();if(matched!=null&&matched.enabled)matched.Observed();
        var wallRecorder=GetComponent<MazeWallRecoveryRecorder>();if(wallRecorder!=null&&wallRecorder.enabled)wallRecorder.Observed();
        var entrance=GetComponent<MazeEntranceRecorder>();if(entrance!=null&&entrance.enabled)entrance.Observed();
        var human=GetComponent<MazeHumanRecorder>();if(human!=null&&human.enabled)human.Observed();
        var recoveryHuman=GetComponent<MazeHumanRecoveryRecorder>();if(recoveryHuman!=null&&recoveryHuman.enabled)recoveryHuman.Observed();
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        if (!episodeStarted || episodeEnding) return;
        var matched=GetComponent<MazeMatchedRecovery>();if(matched!=null&&matched.enabled)matched.Apply(actions);
        var wallRecorder=GetComponent<MazeWallRecoveryRecorder>();if(wallRecorder!=null&&wallRecorder.enabled)wallRecorder.Apply(actions);
        var entrance=GetComponent<MazeEntranceRecorder>();if(entrance!=null&&entrance.enabled)entrance.Record(actions);
        var human=GetComponent<MazeHumanRecorder>();if(human!=null&&human.enabled)human.Record(actions);
        var recoveryHuman=GetComponent<MazeHumanRecoveryRecorder>();if(recoveryHuman!=null&&recoveryHuman.enabled)recoveryHuman.Record(actions);
        var capture=GetComponent<MazeFailureCapture>();
        if(capture!=null && capture.enabled)capture.ActionReceived(actions);
        Vector2 movement = Vector2.ClampMagnitude(new Vector2(
            actions.ContinuousActions[0], actions.ContinuousActions[1]), 1f);
        Vector3 velocity = body.linearVelocity;
        body.linearVelocity = new Vector3(movement.x * moveSpeed, velocity.y, movement.y * moveSpeed);
        var memory=GetComponent<MazeExplorationMemory>();if(memory!=null&&memory.enabled)memory.Applied(movement);
        var lifecycle=GetComponent<MazeRecoveryLifecycle>();if(lifecycle!=null&&lifecycle.enabled)lifecycle.Applied(movement);
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var recoveryHuman=GetComponent<MazeHumanRecoveryRecorder>();if(recoveryHuman!=null&&recoveryHuman.enabled){var action=recoveryHuman.GetAction();var recoveryOutput=actionsOut.ContinuousActions;recoveryOutput[0]=action.x;recoveryOutput[1]=action.y;return;}
        var human=GetComponent<MazeHumanRecorder>();if(human!=null&&human.enabled){var action=human.GetAction();var humanOutput=actionsOut.ContinuousActions;humanOutput[0]=action.x;humanOutput[1]=action.y;return;}
        var teacher=GetComponent<MazeDemonstrationTeacher>();
        if(teacher!=null && teacher.enabled){var action=teacher.GetAction();var teacherOutput=actionsOut.ContinuousActions;teacherOutput[0]=action.x;teacherOutput[1]=action.y;return;}
        Vector2 movement = Vector2.zero;
#if ENABLE_INPUT_SYSTEM
        Keyboard keyboard = Keyboard.current;
        if (keyboard != null)
        {
            movement.x = (keyboard.dKey.isPressed || keyboard.rightArrowKey.isPressed ? 1f : 0f)
                - (keyboard.aKey.isPressed || keyboard.leftArrowKey.isPressed ? 1f : 0f);
            movement.y = (keyboard.wKey.isPressed || keyboard.upArrowKey.isPressed ? 1f : 0f)
                - (keyboard.sKey.isPressed || keyboard.downArrowKey.isPressed ? 1f : 0f);
        }
#elif ENABLE_LEGACY_INPUT_MANAGER
        movement = new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical"));
#endif
        ActionSegment<float> output = actionsOut.ContinuousActions;
        output[0] = movement.x;
        output[1] = movement.y;
    }

    private void FixedUpdate()
    {
        if (!episodeStarted) return;
        if (episodeEnding)
        {
            if(HoldTerminalForDiagnostics)return;
            EndEpisode();
            return;
        }
        episodeSeconds += Time.fixedDeltaTime;
        float tickTimePenalty = timePenaltyPerSecond * Time.fixedDeltaTime;
        if (normalizeTimeByStart && CurrentTimeReferenceSeconds > 0f)
            tickTimePenalty *= medianTimeReferenceSeconds / CurrentTimeReferenceSeconds;
        episodeTimePenalty += tickTimePenalty;
        AddReward(tickTimePenalty);

        if (body.position.y < ground.bounds.min.y - fallDistance)
        {
            falls++;
            FinishEpisode("Fall", fallReward);
            return;
        }

        if (episodeTimeLimitSeconds > 0f && episodeSeconds >= episodeTimeLimitSeconds)
        {
            timeouts++;
            FinishEpisode("Timeout", timeoutReward);
            return;
        }


        if (useExplorationRewards) UpdateExplorationRewards(Time.fixedDeltaTime);
        if (stageReward != null) AddReward(stageReward.Observe(body.position, Time.fixedDeltaTime));
        if (routeReward != null) UpdateRouteProgress();
    }

    // Potential-based shaping: going back and forth sums to zero, so it cannot be farmed.
    private void UpdateRouteProgress()
    {
        float distance = routeReward.Distance(body.position);
        if (distance < 0f) return; // inside wall clearance: keep the last valid distance
        if (lastRouteDistance >= 0f)
        {
            float gained = Mathf.Clamp(lastRouteDistance - distance, -1f, 1f);
            float reward = gained * routeProgressPerMeter;
            RouteProgressTotal += reward;
            AddReward(reward);
        }
        lastRouteDistance = distance;
    }

    private void UpdateExplorationRewards(float deltaTime)
    {
        Vector3 position = body.position;
        // Reward actual safe-floor visits once per episode, never a route or direction hint.
        RaycastHit floorHit;
        if (ground.Raycast(new Ray(position + Vector3.up, Vector3.down), out floorHit, 4f)
            && visitedCells.Add(GetCell(position)))
        {
            float reward = Mathf.Min(newCellReward, Mathf.Max(0f, maxExplorationReward - explorationPaid));
            explorationPaid += reward;
            AddReward(reward);
        }
        Vector2 displacement = new Vector2(position.x - stationaryAnchor.x, position.z - stationaryAnchor.z);
        if (displacement.sqrMagnitude >= 0.25f)
        {
            stationaryAnchor = position;
            stationarySeconds = 0f;
            nextStationaryPenalty = 2f;
        }
        else
        {
            stationarySeconds += deltaTime;
            while (stationarySeconds >= nextStationaryPenalty)
            {
                AddReward(stationaryPenalty);
                StationaryPenaltyCount++;
                nextStationaryPenalty += 1f;
            }
        }
    }

    // Training aid: still only the template SpawnPoints, just sampled more often for weak starts.
    private int PickSpawnIndex()
    {
        if (focusSpawnIndices != null && focusSpawnIndices.Length > 0 && UnityEngine.Random.value < focusSpawnChance)
            return Mathf.Clamp(focusSpawnIndices[UnityEngine.Random.Range(0, focusSpawnIndices.Length)], 0, spawnPoints.childCount - 1);
        return UnityEngine.Random.Range(0, spawnPoints.childCount);
    }

    private Vector2Int GetCell(Vector3 position)
    {
        Vector3 local = position - ground.bounds.center;
        return new Vector2Int(Mathf.FloorToInt(local.x / 2f), Mathf.FloorToInt(local.z / 2f));
    }

    private void OnCollisionEnter(Collision collision) { CheckContact(collision.collider); }
    private void OnTriggerEnter(Collider other) { CheckContact(other); }

    private void CheckContact(Collider other)
    {
        if (!episodeStarted || episodeEnding) return;
        if (other.transform == goal || other.transform.IsChildOf(goal))
        {
            goalsReached++;
            FinishEpisode("Goal", goalReward);
        }
        else if (obstacles != null && other.transform.IsChildOf(obstacles))
        {
            obstacleHits++;
            FinishEpisode("Obstacle", obstacleReward);
        }
        else if (other.CompareTag("wall") && episodeSeconds >= nextWallPenaltyTime)
        {
            AddReward(wallContactPenalty);
            nextWallPenaltyTime = episodeSeconds + 1f;
        }
    }

    private void FinishEpisode(string outcome, float terminalReward)
    {
        LastTerminalReward=terminalReward;
        AddReward(terminalReward);
        episodeEnding = true;
        RecordOutcome(outcome);
        // EndEpisode is deferred until the next physics tick to ignore duplicate contacts.
    }

    private void RecordOutcome(string outcome)
    {
        outcomeRecorded = true;
        lastOutcome = outcome;
        lastCompletedSpawnIndex = currentSpawnIndex;
        lastEpisodeSeconds = episodeSeconds;
        LastEpisodePosition = transform.localPosition;
        LastEpisodeTimePenalty = episodeTimePenalty;
        LastEpisodeTotalReward = GetCumulativeReward();
        var stats = Academy.Instance.StatsRecorder;
        stats.Add("Maze/Success", outcome == "Goal" ? 1f : 0f);
        stats.Add("Maze/Fall", outcome == "Fall" ? 1f : 0f);
        stats.Add("Maze/Obstacle", outcome == "Obstacle" ? 1f : 0f);
        stats.Add("Maze/Timeout", outcome == "Timeout" ? 1f : 0f);
        stats.Add("Maze/EpisodeSeconds", episodeSeconds);
        stats.Add("Maze/TimePenalty", episodeTimePenalty);
        stats.Add("Maze/VisitedCells", visitedCells.Count);
        stats.Add("Maze/StageReward", StageRewardTotal);
        stats.Add("Maze/HighestStage", HighestStage);
        stats.Add("Maze/RouteProgress", RouteProgressTotal);
        stats.Add("Maze/Spawn" + (currentSpawnIndex + 1) + "Success", outcome == "Goal" ? 1f : 0f);
        var capture=GetComponent<MazeFailureCapture>();
        if(capture!=null && capture.enabled)capture.TerminalRecorded(outcome);
        var matched=GetComponent<MazeMatchedRecovery>();if(matched!=null&&matched.enabled)matched.Terminal(outcome);
        var human=GetComponent<MazeHumanRecorder>();if(human!=null&&human.enabled)human.Terminal(outcome);
        var recoveryHuman=GetComponent<MazeHumanRecoveryRecorder>();if(recoveryHuman!=null&&recoveryHuman.enabled)recoveryHuman.Terminal(outcome);
    }
}
