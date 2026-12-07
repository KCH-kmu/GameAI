using System;
using System.Collections.Generic;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

/// <summary>
/// Maze Agent (student 5973377).
/// Observations (14 vector) : goal offset x/z, own position x/z, velocity x/z, 8 downward floor probes.
/// Plus a 360-degree ray sensor (GAI_FP_5973377_RaySensor: 12 rays per side, 180 deg, length 20, 2 stacks,
/// tags wall / obstacle / goal) on the same GameObject.
/// Actions (2 continuous) : planar velocity x/z (no jump).
/// Episode : respawn only at the template SpawnPoints; ends on goal, fall, obstacle contact or 120 s timeout.
/// Rewards : goal +5, obstacle -3, fall -1, timeout -1, time -0.005/s, wall touch -0.005,
///           +0.1 for each of 4 maze rings entered in order, +0.05 per metre of shortest-path progress (potential based).
/// The maze, obstacles and goal are never modified.
/// </summary>
[RequireComponent(typeof(Rigidbody))]
public class GAI_FP_5973377_Agent : Agent
{
    public const int VectorObservationCount = 14;

    [Header("Movement")]
    [SerializeField, Min(0.1f)] float moveSpeed = 6f;

    [Header("Environment (found automatically under the parent Environment)")]
    [SerializeField] Transform spawnPoints;
    [SerializeField] Transform goal;
    [SerializeField] Collider ground;
    [SerializeField, Min(0f)] float spawnHeightOffset = 0.55f;
    [SerializeField, Min(0.1f)] float fallDistance = 5f;
    [SerializeField, Min(1f)] float observationDistance = 60f;
    [SerializeField, Min(0.1f)] float floorProbeDistance = 1.5f;

    [Header("Rewards")]
    [SerializeField] float goalReward = 5f;
    [SerializeField] float fallReward = -1f;
    [SerializeField] float obstacleReward = -3f;
    [SerializeField] float timeoutReward = -1f;
    [SerializeField] float timePenaltyPerSecond = -0.005f;
    [SerializeField] float wallContactPenalty = -0.005f;
    [SerializeField, Min(0f)] float episodeTimeLimitSeconds = 120f;
    [SerializeField] bool useStageRewards = true;
    [SerializeField] float stageReward = 0.1f;
    [SerializeField] bool useRouteProgressReward = true;
    [SerializeField, Min(0f)] float routeProgressPerMeter = 0.05f;

    [Header("Spawning (template SpawnPoints only)")]
    [Tooltip("-1 = random SpawnPoint each episode")]
    public int ForcedSpawnIndex = -1;
    public bool RetrySameSpawnAfterObstacle = true;
    [Tooltip("Optional training aid: zero-based SpawnPoints sampled with focusSpawnChance")]
    [SerializeField] int[] focusSpawnIndices = new int[0];
    [SerializeField, Range(0f, 1f)] float focusSpawnChance = 0f;

    [Header("Play session status (read only)")]
    [SerializeField] int currentSpawnIndex = -1;
    [SerializeField] int goalsReached;
    [SerializeField] int falls;
    [SerializeField] int obstacleHits;
    [SerializeField] int timeouts;
    [SerializeField] string lastOutcome = "Not started";
    [SerializeField] float lastEpisodeSeconds;
    public int GoalsReached => goalsReached;
    public int Falls => falls;
    public int ObstacleHits => obstacleHits;
    public int Timeouts => timeouts;
    public string LastOutcome => lastOutcome;
    public float LastEpisodeSeconds => lastEpisodeSeconds;
    public int LastCompletedSpawnIndex { get; private set; } = -1;
    public int CurrentSpawnIndex => currentSpawnIndex;

    Rigidbody body;
    Transform obstacles;
    StageRings stages;
    RouteDistance route;
    bool episodeStarted, episodeEnding, outcomeRecorded;
    float episodeSeconds, nextWallPenaltyTime, lastRouteDistance = -1f;

    public override void Initialize()
    {
        body = GetComponent<Rigidbody>();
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
            throw new InvalidOperationException("Maze Agent requires Goal, Maze/Ground and 8 SpawnPoints in its Environment.");

        body.useGravity = true;
        body.isKinematic = false;
        body.constraints = RigidbodyConstraints.FreezeRotation;
        body.interpolation = RigidbodyInterpolation.Interpolate;
        body.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
        if (useStageRewards) stages = new StageRings(environment, ground, stageReward);
        if (useRouteProgressReward) route = new RouteDistance(environment, ground, goal);
    }

    public override void OnEpisodeBegin()
    {
        // MaxStep resets (if used) are recorded as timeouts.
        if (episodeStarted && !outcomeRecorded && episodeSeconds > 0f) { timeouts++; RecordOutcome("Timeout"); }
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
        episodeStarted = true;
        episodeEnding = false;
        outcomeRecorded = false;
        episodeSeconds = 0f;
        nextWallPenaltyTime = 0f;
        if (stages != null) stages.Reset(position);
        lastRouteDistance = route != null ? route.Distance(position) : -1f;
        if (lastOutcome == "Not started") lastOutcome = "Started";
    }

    int PickSpawnIndex()
    {
        if (focusSpawnIndices != null && focusSpawnIndices.Length > 0 && UnityEngine.Random.value < focusSpawnChance)
            return Mathf.Clamp(focusSpawnIndices[UnityEngine.Random.Range(0, focusSpawnIndices.Length)], 0, spawnPoints.childCount - 1);
        return UnityEngine.Random.Range(0, spawnPoints.childCount);
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        Vector3 toGoal = goal.position - body.position;
        Vector3 localPosition = body.position - ground.bounds.center;
        sensor.AddObservation(toGoal.x / observationDistance);
        sensor.AddObservation(toGoal.z / observationDistance);
        sensor.AddObservation(localPosition.x / (observationDistance * 0.5f));
        sensor.AddObservation(localPosition.z / (observationDistance * 0.5f));
        sensor.AddObservation(body.linearVelocity.x / moveSpeed);
        sensor.AddObservation(body.linearVelocity.z / moveSpeed);
        // Eight downward probes: 1 = floor below that point, 0 = platform edge.
        for (int i = 0; i < 8; i++)
        {
            float angle = i * Mathf.PI * 0.25f;
            Vector3 origin = body.position + Vector3.up + new Vector3(Mathf.Cos(angle), 0f, Mathf.Sin(angle)) * floorProbeDistance;
            sensor.AddObservation(ground.Raycast(new Ray(origin, Vector3.down), out _, 4f) ? 1f : 0f);
        }
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        if (!episodeStarted || episodeEnding) return;
        Vector2 movement = Vector2.ClampMagnitude(new Vector2(actions.ContinuousActions[0], actions.ContinuousActions[1]), 1f);
        Vector3 velocity = body.linearVelocity;
        body.linearVelocity = new Vector3(movement.x * moveSpeed, velocity.y, movement.y * moveSpeed); // y untouched: no jump
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        Vector2 movement = Vector2.zero;
#if ENABLE_INPUT_SYSTEM
        Keyboard keyboard = Keyboard.current;
        if (keyboard != null)
        {
            movement.x = (keyboard.dKey.isPressed || keyboard.rightArrowKey.isPressed ? 1f : 0f) - (keyboard.aKey.isPressed || keyboard.leftArrowKey.isPressed ? 1f : 0f);
            movement.y = (keyboard.wKey.isPressed || keyboard.upArrowKey.isPressed ? 1f : 0f) - (keyboard.sKey.isPressed || keyboard.downArrowKey.isPressed ? 1f : 0f);
        }
#elif ENABLE_LEGACY_INPUT_MANAGER
        movement = new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical"));
#endif
        var output = actionsOut.ContinuousActions;
        output[0] = movement.x;
        output[1] = movement.y;
    }

    void FixedUpdate()
    {
        if (!episodeStarted) return;
        if (episodeEnding) { EndEpisode(); return; } // deferred one tick to ignore duplicate contacts
        episodeSeconds += Time.fixedDeltaTime;
        AddReward(timePenaltyPerSecond * Time.fixedDeltaTime);
        if (body.position.y < ground.bounds.min.y - fallDistance) { falls++; FinishEpisode("Fall", fallReward); return; }
        if (episodeTimeLimitSeconds > 0f && episodeSeconds >= episodeTimeLimitSeconds) { timeouts++; FinishEpisode("Timeout", timeoutReward); return; }
        if (stages != null) AddReward(stages.Observe(body.position, Time.fixedDeltaTime));
        if (route != null)
        {
            float distance = route.Distance(body.position);
            if (distance >= 0f)
            {
                if (lastRouteDistance >= 0f) AddReward(Mathf.Clamp(lastRouteDistance - distance, -1f, 1f) * routeProgressPerMeter);
                lastRouteDistance = distance;
            }
        }
    }

    void OnCollisionEnter(Collision collision) { CheckContact(collision.collider); }
    void OnTriggerEnter(Collider other) { CheckContact(other); }

    void CheckContact(Collider other)
    {
        if (!episodeStarted || episodeEnding) return;
        if (other.transform == goal || other.transform.IsChildOf(goal)) { goalsReached++; FinishEpisode("Goal", goalReward); }
        else if (obstacles != null && other.transform.IsChildOf(obstacles)) { obstacleHits++; FinishEpisode("Obstacle", obstacleReward); }
        else if (other.CompareTag("wall") && episodeSeconds >= nextWallPenaltyTime) { AddReward(wallContactPenalty); nextWallPenaltyTime = episodeSeconds + 1f; }
    }

    void FinishEpisode(string outcome, float terminalReward)
    {
        AddReward(terminalReward);
        episodeEnding = true;
        RecordOutcome(outcome);
    }

    void RecordOutcome(string outcome)
    {
        outcomeRecorded = true;
        lastOutcome = outcome;
        LastCompletedSpawnIndex = currentSpawnIndex;
        lastEpisodeSeconds = episodeSeconds;
        var stats = Academy.Instance.StatsRecorder;
        stats.Add("Maze/Success", outcome == "Goal" ? 1f : 0f);
        stats.Add("Maze/Fall", outcome == "Fall" ? 1f : 0f);
        stats.Add("Maze/Obstacle", outcome == "Obstacle" ? 1f : 0f);
        stats.Add("Maze/Timeout", outcome == "Timeout" ? 1f : 0f);
        stats.Add("Maze/EpisodeSeconds", episodeSeconds);
        stats.Add("Maze/HighestStage", stages != null ? stages.HighestRegion : 0);
        stats.Add("Maze/Spawn" + (currentSpawnIndex + 1) + "Success", outcome == "Goal" ? 1f : 0f);
    }

    /// <summary>Reward bookkeeping only: +reward the first time each maze ring (outer, middle, inner, core) is entered in order.</summary>
    sealed class StageRings
    {
        readonly List<Bounds> walls = new List<Bounds>();
        readonly Bounds floor;
        readonly Rect[] regions;
        readonly float reward;
        Vector3 previous;
        int candidate = -1;
        bool entryArmed;
        float dwell;
        public int HighestRegion { get; private set; }

        public StageRings(Transform environment, Collider ground, float reward)
        {
            this.reward = reward;
            floor = ground.bounds;
            var named = new Dictionary<string, Bounds>();
            foreach (var c in environment.GetComponentsInChildren<Collider>(true))
                if (c.CompareTag("wall")) { walls.Add(c.bounds); named[c.name] = c.bounds; }
            // Ring boundaries join the real wall ends across the openings of the template maze.
            var outer = Rect.MinMaxRect(named["Cube (10)"].center.x, named["Cube (13)"].center.z, named["Cube (11)"].center.x, named["Cube (16)"].center.z);
            var middle = Rect.MinMaxRect(named["Cube (7)"].center.x, named["Cube (6)"].center.z, named["Cube (8)"].center.x, named["Cube (9)"].center.z);
            var inner = Rect.MinMaxRect(named["Cube (2)"].center.x, named["Cube (5)"].center.z, named["Cube (3)"].center.x, named["Cube (4)"].center.z);
            var core = Rect.MinMaxRect(named["Cube"].min.x - .5f, named["Cube (1)"].center.z, named["Cube"].max.x + .5f, named["Cube"].center.z);
            regions = new[] { outer, middle, inner, core };
        }

        static bool Inside(Rect r, Vector3 p, float margin)
            => p.x > r.xMin + margin && p.x < r.xMax - margin && p.z > r.yMin + margin && p.z < r.yMax - margin;

        int Region(Vector3 p)
        {
            if (p.x < floor.min.x + .5f || p.x > floor.max.x - .5f || p.z < floor.min.z + .5f || p.z > floor.max.z - .5f ||
                p.y < floor.max.y || p.y > floor.max.y + 3f) return -1;
            foreach (var b in walls)
                if (p.x >= b.min.x - .45f && p.x <= b.max.x + .45f && p.z >= b.min.z - .45f && p.z <= b.max.z + .45f) return -1;
            for (int i = regions.Length - 1; i >= 0; i--)
            {
                if (Inside(regions[i], p, .15f)) return i + 1;
                if (Inside(regions[i], p, -.15f)) return -1; // neutral band against jitter
            }
            return 0;
        }

        public void Reset(Vector3 position)
        {
            previous = position;
            int region = Region(position);
            HighestRegion = Math.Max(0, region);
            entryArmed = region >= 0;
            candidate = -1; dwell = 0;
        }

        public float Observe(Vector3 position, float dt)
        {
            var delta = position - previous;
            bool valid = dt > 0 && dt <= .1f && delta.magnitude <= 8f * dt + .02f;
            if (valid && delta.sqrMagnitude > 0)
                foreach (var b in walls)
                    if (b.IntersectRay(new Ray(previous, delta.normalized), out float hit) && hit <= delta.magnitude) { valid = false; break; }
            previous = position;
            int region = Region(position);
            if (!valid) { candidate = -1; dwell = 0; entryArmed = false; return 0; }
            if (region < 0) { candidate = -1; dwell = 0; return 0; }
            if (region <= HighestRegion) entryArmed = true;
            if (region == HighestRegion + 1 && entryArmed)
            {
                if (candidate != region) { candidate = region; dwell = 0; }
                dwell += dt;
                if (dwell >= .1f) { HighestRegion = region; candidate = -1; dwell = 0; return reward; }
            }
            else { candidate = -1; dwell = 0; }
            return 0;
        }
    }

    /// <summary>Reward bookkeeping only: static-wall shortest-path distance to the goal on a 0.5 m grid (never observed).</summary>
    sealed class RouteDistance
    {
        const float Step = 0.5f;
        readonly Vector3 origin;
        readonly int n;
        readonly float[,] distance;

        public RouteDistance(Transform environment, Collider floor, Transform goal)
        {
            n = Mathf.RoundToInt(60f / Step) + 1;
            origin = floor.bounds.center - new Vector3(30, 0, 30);
            distance = new float[n, n];
            var walls = new List<Bounds>();
            foreach (var c in environment.GetComponentsInChildren<Collider>())
                if (c.CompareTag("wall")) { var b = c.bounds; b.Expand(new Vector3(1.1f, 0, 1.1f)); walls.Add(b); }
            for (int x = 0; x < n; x++)
                for (int z = 0; z < n; z++)
                {
                    var p = origin + new Vector3(x * Step, 2, z * Step);
                    bool blocked = x < 2 || z < 2 || x >= n - 2 || z >= n - 2;
                    foreach (var b in walls) if (p.x >= b.min.x && p.x <= b.max.x && p.z >= b.min.z && p.z <= b.max.z) { blocked = true; break; }
                    distance[x, z] = blocked ? -2 : -1;
                }
            var g = Cell(goal.position);
            var queue = new Queue<Vector2Int>();
            distance[g.x, g.y] = 0;
            queue.Enqueue(g);
            var dirs = new[] { Vector2Int.up, Vector2Int.down, Vector2Int.left, Vector2Int.right };
            while (queue.Count > 0)
            {
                var c = queue.Dequeue();
                foreach (var d in dirs)
                {
                    var v = c + d;
                    if (v.x < 0 || v.y < 0 || v.x >= n || v.y >= n || distance[v.x, v.y] != -1) continue;
                    distance[v.x, v.y] = distance[c.x, c.y] + Step;
                    queue.Enqueue(v);
                }
            }
        }

        Vector2Int Cell(Vector3 p) => new Vector2Int(Mathf.Clamp(Mathf.RoundToInt((p.x - origin.x) / Step), 0, n - 1), Mathf.Clamp(Mathf.RoundToInt((p.z - origin.z) / Step), 0, n - 1));
        public float Distance(Vector3 p) { var c = Cell(p); return distance[c.x, c.y]; }
    }
}
