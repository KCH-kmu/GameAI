#if UNITY_EDITOR
using System.Collections;
using System.Collections.Generic;
using NUnit.Framework;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.TestTools;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.LowLevel;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;

public class MazeAgentPlayModeTests
{
    private FP_0000000_Agent agent;
    private Rigidbody body;
    private Transform spawns;
    private static readonly WaitForFixedUpdate Tick = new WaitForFixedUpdate();

    [UnitySetUp]
    public IEnumerator LoadTemplate()
    {
        EditorSceneManager.LoadSceneInPlayMode(
            "Assets/AIG-Works/MazeProject/Scenes/FPMainScene.unity",
            new LoadSceneParameters(LoadSceneMode.Single));
        yield return null;
        yield return Tick;
        agent = Object.FindFirstObjectByType<FP_0000000_Agent>();
        Assert.That(agent, Is.Not.Null);
        body = agent.GetComponent<Rigidbody>();
        spawns = agent.transform.parent.Find("SpawnPoints");
        // ML-Agents 4.1 subscribes in Awake and unsubscribes only in OnDestroy;
        // disabling this component still overwrites our injected actions with zero.
        Object.Destroy(agent.GetComponent<DecisionRequester>());
        yield return null;
        yield return Tick;
    }

    private void Move(float x, float z)
    {
        agent.OnActionReceived(new ActionBuffers(new[] { x, z }, new int[0]));
    }

    private void ConfigureTimeRewards(float limit)
    {
        // These tests span several episodes and need normal ML-Agents decision
        // bookkeeping; the movement fixture normally removes this component.
        var requester = agent.GetComponent<DecisionRequester>();
        if (requester == null) requester = agent.gameObject.AddComponent<DecisionRequester>();
        requester.DecisionPeriod = 1;
        var serialized = new UnityEditor.SerializedObject(agent);
        serialized.FindProperty("episodeTimeLimitSeconds").floatValue = limit;
        serialized.FindProperty("timePenaltyPerSecond").floatValue = -0.01f;
        serialized.FindProperty("timeoutReward").floatValue = -1f;
        serialized.FindProperty("goalReward").floatValue = 5f;
        serialized.FindProperty("wallContactPenalty").floatValue = 0f;
        serialized.FindProperty("useExplorationRewards").boolValue = false;
        serialized.ApplyModifiedPropertiesWithoutUndo();
        agent.transform.parent.Find("Obstacles").gameObject.SetActive(false);
        agent.MaxStep = 0;
        agent.ForcedSpawnIndex = 0;
        agent.EndEpisode();
        // The fixture removes DecisionRequester. Submit the next episode's
        // first decision so ML-Agents clears its internal terminal flag.
        agent.RequestDecision();
    }

    [UnityTest]
    public IEnumerator TimeBudgetTimesOutOnceAndPenalizesElapsedSeconds()
    {
        ConfigureTimeRewards(0.2f);
        int before = agent.Timeouts;
        int episodes = agent.CompletedEpisodes;
        for (int i = 0; i < 100 && agent.Timeouts == before; i++) yield return Tick;
        Assert.That(agent.Timeouts, Is.EqualTo(before + 1));
        Assert.That(agent.LastOutcome, Is.EqualTo("Timeout"));
        Assert.That(agent.LastEpisodeSeconds, Is.InRange(0.2f, 0.24f));
        Assert.That(agent.LastEpisodeTimePenalty, Is.EqualTo(-0.01f * agent.LastEpisodeSeconds).Within(0.00001f));
        Assert.That(agent.LastEpisodeTotalReward, Is.EqualTo(-1f + agent.LastEpisodeTimePenalty).Within(0.00001f));
        for (int i = 0; i < 3; i++) yield return Tick;
        Assert.That(agent.CompletedEpisodes, Is.EqualTo(episodes + 1));
        Assert.That(agent.Timeouts, Is.EqualTo(before + 1));
        AssertAtSpawn();
    }

    [UnityTest]
    public IEnumerator LongerGoalRunsHaveLowerTimeReward()
    {
        float firstTotal = 0f;
        for (int trial = 0; trial < 2; trial++)
        {
            ConfigureTimeRewards(5f);
            for (int i = 0; i < (trial == 0 ? 10 : 30); i++) yield return Tick;
            int goals = agent.GoalsReached;
            Place(agent.transform.parent.Find("Goal").position);
            for (int i = 0; i < 20 && agent.GoalsReached == goals; i++) { Move(-1, 0); yield return Tick; }
            Assert.That(agent.GoalsReached, Is.EqualTo(goals + 1));
            Assert.That(agent.LastEpisodeTotalReward, Is.EqualTo(5f - 0.01f * agent.LastEpisodeSeconds).Within(0.0001f));
            if (trial == 0) firstTotal = agent.LastEpisodeTotalReward;
            else Assert.That(agent.LastEpisodeTotalReward, Is.LessThan(firstTotal - 0.003f));
            for (int i = 0; i < 3; i++) yield return Tick;
        }
    }

    private void Place(Vector3 position)
    {
        body.position = position;
        agent.transform.position = position;
        body.linearVelocity = Vector3.zero;
        Physics.SyncTransforms();
    }

    private void AssertAtSpawn()
    {
        Vector3 expected = spawns.GetChild(agent.CurrentSpawnIndex).position;
        Assert.That(body.position.x, Is.EqualTo(expected.x).Within(0.02f));
        Assert.That(body.position.z, Is.EqualTo(expected.z).Within(0.02f));
        Assert.That(body.position.y, Is.GreaterThan(expected.y));
    }

    [Test]
    public void SceneUsesTrainingActionsAndObservations()
    {
        var behavior = agent.GetComponent<BehaviorParameters>();
        Assert.That(behavior.BehaviorType, Is.EqualTo(BehaviorType.Default));
        Assert.That(behavior.BrainParameters.ActionSpec.NumContinuousActions, Is.EqualTo(2));
        Assert.That(behavior.BrainParameters.ActionSpec.NumDiscreteActions, Is.Zero);
        Assert.That(behavior.BrainParameters.VectorObservationSize, Is.EqualTo(14));
        Assert.That(body.useGravity, Is.True);
        Assert.That(body.constraints & RigidbodyConstraints.FreezePositionY, Is.EqualTo(RigidbodyConstraints.None));
    }

    [Test]
    public void ResetsUseAllEightSpawnsAndClearMomentum()
    {
        Random.State previous = Random.state;
        try
        {
            Random.InitState(1729);
            var visited = new HashSet<int>();
            for (int i = 0; i < 128; i++)
            {
                body.linearVelocity = new Vector3(3, -4, 2);
                body.rotation = Quaternion.Euler(0, 90, 0);
                agent.EndEpisode();
                AssertAtSpawn();
                Assert.That(body.linearVelocity, Is.EqualTo(Vector3.zero));
                Assert.That(body.angularVelocity, Is.EqualTo(Vector3.zero));
                Assert.That(Quaternion.Angle(body.rotation, spawns.GetChild(agent.CurrentSpawnIndex).rotation), Is.LessThan(0.01f));
                visited.Add(agent.CurrentSpawnIndex);
            }
            Assert.That(visited.Count, Is.EqualTo(8));
        }
        finally { Random.state = previous; }
    }

    [UnityTest]
    public IEnumerator MovementIsPhysicalAndDiagonalSpeedIsLimited()
    {
        Place(new Vector3(-25, 1.05f, -25));
        for (int i = 0; i < 15; i++) { Move(1, 0); yield return Tick; }
        Assert.That(body.position.x, Is.GreaterThan(-24));
        body.linearVelocity = new Vector3(0, -2, 0);
        Move(1, 1);
        Vector3 velocity = body.linearVelocity;
        Assert.That(new Vector2(velocity.x, velocity.z).magnitude, Is.EqualTo(6).Within(0.001f));
        Assert.That(velocity.y, Is.EqualTo(-2));
        Move(0, 0);
        Assert.That(body.linearVelocity.x, Is.Zero);
        Assert.That(body.linearVelocity.z, Is.Zero);
    }

    [UnityTest]
    public IEnumerator WallsBlockMovementWithoutCountingAsGoal()
    {
        Place(new Vector3(-14.5f, 1.05f, -23));
        for (int i = 0; i < 50; i++) { Move(0, 1); yield return Tick; }
        Assert.That(body.position.z, Is.GreaterThan(-22));
        Assert.That(body.position.z, Is.LessThan(-20.9f));
        Assert.That(agent.GoalsReached, Is.Zero);
        Assert.That(agent.Falls, Is.Zero);
    }

    [UnityTest]
    public IEnumerator GoalContactAwardsOnceAndRespawns()
    {
        Transform goal = agent.transform.parent.Find("Goal");
        int successes = agent.GoalsReached;
        int episodes = agent.CompletedEpisodes;
        Place(goal.position + Vector3.right * 1.2f);
        for (int i = 0; i < 20 && agent.GoalsReached == successes; i++)
        {
            Move(-1, 0);
            yield return Tick;
        }
        Assert.That(agent.GoalsReached, Is.EqualTo(successes + 1));
        for (int i = 0; i < 3; i++) yield return Tick;
        Assert.That(agent.CompletedEpisodes, Is.EqualTo(episodes + 1));
        AssertAtSpawn();
        Assert.That(agent.GoalsReached, Is.EqualTo(successes + 1));
    }

    [UnityTest]
    public IEnumerator WalkingOffPlatformFallsAndRespawns()
    {
        int failures = agent.Falls;
        int episodes = agent.CompletedEpisodes;
        Place(new Vector3(29, 1.05f, -25));
        for (int i = 0; i < 150 && agent.Falls == failures; i++)
        {
            Move(1, 0);
            yield return Tick;
        }
        Assert.That(agent.Falls, Is.EqualTo(failures + 1));
        for (int i = 0; i < 3; i++) yield return Tick;
        Assert.That(agent.CompletedEpisodes, Is.EqualTo(episodes + 1));
        AssertAtSpawn();
        Assert.That(body.linearVelocity.x, Is.Zero);
        Assert.That(body.linearVelocity.z, Is.Zero);
        Assert.That(agent.GoalsReached, Is.Zero);
    }

    [UnityTest]
    public IEnumerator KeyboardWASDAndArrowsFeedActionsWithoutJump()
    {
        var keyboard = InputSystem.AddDevice<Keyboard>();
        var previousInputBehavior = InputSystem.settings.editorInputBehaviorInPlayMode;
        InputSystem.settings.editorInputBehaviorInPlayMode = InputSettings.EditorInputBehaviorInPlayMode.AllDeviceInputAlwaysGoesToGameView;
        try
        {
            InputSystem.QueueStateEvent(keyboard, new KeyboardState(Key.W, Key.D, Key.Space));
            InputSystem.Update();
            var actions = new ActionBuffers(new float[2], new int[0]);
            agent.Heuristic(in actions);
            Assert.That(actions.ContinuousActions[0], Is.EqualTo(1));
            Assert.That(actions.ContinuousActions[1], Is.EqualTo(1));
            InputSystem.QueueStateEvent(keyboard, new KeyboardState(Key.DownArrow, Key.LeftArrow));
            InputSystem.Update();
            agent.Heuristic(in actions);
            Assert.That(actions.ContinuousActions[0], Is.EqualTo(-1));
            Assert.That(actions.ContinuousActions[1], Is.EqualTo(-1));
        }
        finally
        {
            InputSystem.RemoveDevice(keyboard);
            InputSystem.settings.editorInputBehaviorInPlayMode = previousInputBehavior;
        }
        yield return null;
    }

    [Test]
    public void FloorProbesDetectOpenPlatformEdge()
    {
        Place(new Vector3(29.5f, 1.05f, -25f));
        var sensor = new Unity.MLAgents.Sensors.VectorSensor(FP_0000000_Agent.VectorObservationCount);
        agent.CollectObservations(sensor);
        var method = typeof(Unity.MLAgents.Sensors.VectorSensor).GetMethod(
            "GetObservations", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        var observations = (IList<float>)method.Invoke(sensor, null);
        Assert.That(observations.Count, Is.EqualTo(14));
        Assert.That(observations[6], Is.Zero, "East probe must see the cliff.");
        Assert.That(observations[10], Is.EqualTo(1f), "West probe must see safe floor.");
        foreach (float value in observations)
            Assert.That(float.IsNaN(value) || float.IsInfinity(value), Is.False);
        var ray = agent.GetComponent<Unity.MLAgents.Sensors.RayPerceptionSensorComponent3D>();
        CollectionAssert.AreEquivalent(new[] { "wall", "obstacle", "goal" }, ray.DetectableTags);
        Assert.That(ray.MaxRayDegrees, Is.EqualTo(180f));
        Assert.That(ray.ObservationStacks, Is.EqualTo(2));
    }

    [Test]
    public void ObservationsContainGoalPositionAndActionsControlWorldVelocity()
    {
        Place(new Vector3(-25f,1.05f,-25f));
        agent.OmitVelocityForImitation=true;
        var sensor=new Unity.MLAgents.Sensors.VectorSensor(14);
        agent.CollectObservations(sensor);
        var method=typeof(Unity.MLAgents.Sensors.VectorSensor).GetMethod("GetObservations",System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.NonPublic);
        var values=(IList<float>)method.Invoke(sensor,null);
        var delta=agent.transform.parent.Find("Goal").position-body.position;
        Assert.That(values[0],Is.EqualTo(delta.x/60f).Within(0.00001f));
        Assert.That(values[1],Is.EqualTo(delta.z/60f).Within(0.00001f));
        Move(-0.5f,0.25f);
        Assert.That(body.linearVelocity.x,Is.EqualTo(-3f).Within(0.001f));
        Assert.That(body.linearVelocity.z,Is.EqualTo(1.5f).Within(0.001f));
        Move(0f,0f);
        Assert.That(body.linearVelocity.x,Is.Zero);
        Assert.That(body.linearVelocity.z,Is.Zero);
    }

    [UnityTest]
    public IEnumerator MovingObstacleContactFailsAndRespawnsOnce()
    {
        var obstacle = agent.transform.parent.Find("Obstacles").GetComponentInChildren<Collider>();
        int previous = agent.ObstacleHits;
        int originalSpawn = agent.CurrentSpawnIndex;
        int episodes = agent.CompletedEpisodes;
        Place(obstacle.bounds.center);
        for (int i = 0; i < 10 && agent.ObstacleHits == previous; i++) yield return Tick;
        Assert.That(agent.ObstacleHits, Is.EqualTo(previous + 1));
        for (int i = 0; i < 3; i++) yield return Tick;
        Assert.That(agent.CompletedEpisodes, Is.EqualTo(episodes + 1));
        Assert.That(agent.LastOutcome, Is.EqualTo("Obstacle"));
        Assert.That(agent.LastTerminalReward, Is.EqualTo(-3f));
        Assert.That(agent.CurrentSpawnIndex, Is.EqualTo(originalSpawn));
        AssertAtSpawn();
    }

    [UnityTest]
    public IEnumerator RevisitingCellsCannotFarmExplorationReward()
    {
        Place(new Vector3(-25f, 1.05f, -25f));
        yield return Tick;
        Place(new Vector3(-23f, 1.05f, -25f));
        yield return Tick;
        float rewardBeforeLoop = agent.GetCumulativeReward();
        for (int i = 0; i < 10; i++)
        {
            Place(new Vector3(i % 2 == 0 ? -25f : -23f, 1.05f, -25f));
            yield return Tick;
        }
        Assert.That(agent.GetCumulativeReward(), Is.LessThanOrEqualTo(rewardBeforeLoop));
    }

    [Test]
    public void ExplorationPaysOnceAndStationaryPenaltyUsesSeconds()
    {
        var flags=System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.NonPublic;
        var type=typeof(FP_0000000_Agent);
        type.GetField("newCellReward",flags).SetValue(agent,0.01f);
        type.GetField("maxExplorationReward",flags).SetValue(agent,1f);
        type.GetField("stationaryPenalty",flags).SetValue(agent,-0.002f);
        var update=type.GetMethod("UpdateExplorationRewards",flags);
        Place(new Vector3(-25f,1.05f,-25f));
        update.Invoke(agent,new object[]{0f});
        float before=agent.GetCumulativeReward();
        Place(new Vector3(-23f,1.05f,-25f));
        update.Invoke(agent,new object[]{0f});
        Assert.That(agent.GetCumulativeReward()-before,Is.EqualTo(0.01f).Within(0.00001f));
        float after=agent.GetCumulativeReward();
        Place(new Vector3(-25f,1.05f,-25f));
        update.Invoke(agent,new object[]{0f});
        Assert.That(agent.GetCumulativeReward(),Is.EqualTo(after).Within(0.00001f));
        update.Invoke(agent,new object[]{1.9f});
        Assert.That(agent.StationaryPenaltyCount,Is.Zero);
        update.Invoke(agent,new object[]{0.11f});
        Assert.That(agent.GetCumulativeReward()-after,Is.EqualTo(-0.002f).Within(0.00001f));
        update.Invoke(agent,new object[]{1f});
        Assert.That(agent.StationaryPenaltyCount,Is.EqualTo(2));
        Place(new Vector3(-24.4f,1.05f,-25f));
        update.Invoke(agent,new object[]{1f});
        update.Invoke(agent,new object[]{1.9f});
        Assert.That(agent.StationaryPenaltyCount,Is.EqualTo(2));
    }
}
#endif
