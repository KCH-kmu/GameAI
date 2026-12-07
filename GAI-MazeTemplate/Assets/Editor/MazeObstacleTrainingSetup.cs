using System;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;

// Builds the standard ML-Agents training scene: obstacles ON, random spawn points, 14 vector obs + 360 ray sensor.
public static class MazeObstacleTrainingSetup
{
    public const string Source = "Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryTraining.unity";
    public const string Target = "Assets/AIG-Works/MazeProject/Scenes/MazeObstacleTraining.unity";
    public const string BehaviorName = "MazeObstacle";

    [MenuItem("Maze/Build Obstacle Training Scene")]
    public static void BuildMenu() { Debug.Log(Build(32)); }

    public static string Build(int environments) { return Build(environments, 0.02f, new int[0], 0f); }

    // Run 02: routePerMeter 0.05, focus = {3,4,5} (spawn 4,5,6) with chance 0.5.
    public static string Build(int environments, float routePerMeter, int[] focusSpawns, float focusChance)
    { return Build(environments, routePerMeter, focusSpawns, focusChance, false); }

    // physicsObstacles: training scene only. Obstacle animators step with physics so that fast-forward
    // training sees the same smooth rotation as 1x play (same clips, speed, position, size).
    public static string Build(int environments, float routePerMeter, int[] focusSpawns, float focusChance, bool physicsObstacles)
    { return Build(environments, routePerMeter, focusSpawns, focusChance, physicsObstacles, false); }

    // originalTemplate: Goal and spinning-bar tags exactly as in MazeProject.unitypackage (training copies only).
    public static string Build(int environments, float routePerMeter, int[] focusSpawns, float focusChance, bool physicsObstacles, bool originalTemplate)
    { return Build(environments, routePerMeter, focusSpawns, focusChance, physicsObstacles, originalTemplate, -3f, -1f); }

    // Run 06: obstacleReward -1.5, timeoutReward -1.5 so that waiting in front of a bar is no safer than trying to pass.
    public static string Build(int environments, float routePerMeter, int[] focusSpawns, float focusChance, bool physicsObstacles, bool originalTemplate,
        float obstaclePenalty, float timeoutPenalty)
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) throw new Exception("Stop play mode first");
        var scene = EditorSceneManager.OpenScene(Source);
        EditorSceneManager.SaveScene(scene, Target);
        scene = EditorSceneManager.OpenScene(Target);
        var agents = UnityEngine.Object.FindObjectsByType<FP_0000000_Agent>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        if (agents.Length != 64) throw new Exception("Expected 64 environments");
        int active = 0;
        foreach (var a in agents)
        {
            var env = a.transform.parent;
            int slot = env.name == "Environment" ? 0 : int.Parse(env.name.Replace("Environment_", ""));
            bool on = slot < environments;
            env.gameObject.SetActive(on);
            if (!on) continue;
            active++;
            var obstacles = env.Find("Obstacles");
            if (obstacles == null) throw new Exception("Missing Obstacles in " + env.name);
            obstacles.gameObject.SetActive(true);
            if (originalTemplate) MazeTeacherCollection.RestoreOriginalTemplate(env);
            foreach (var animator in obstacles.GetComponentsInChildren<Animator>(true))
            {
                animator.updateMode = physicsObstacles ? AnimatorUpdateMode.Fixed : AnimatorUpdateMode.Normal;
                PrefabUtility.RecordPrefabInstancePropertyModifications(animator);
            }
            a.ForcedSpawnIndex = -1;
            a.RetrySameSpawnAfterObstacle = true;
            a.OmitVelocityForImitation = false;

            var b = a.GetComponent<BehaviorParameters>();
            var bs = new SerializedObject(b);
            bs.FindProperty("m_BehaviorName").stringValue = BehaviorName;
            bs.FindProperty("m_BehaviorType").intValue = (int)BehaviorType.Default;
            bs.FindProperty("m_Model").objectReferenceValue = null;
            bs.FindProperty("m_DeterministicInference").boolValue = false;
            bs.FindProperty("m_BrainParameters.VectorObservationSize").intValue = FP_0000000_Agent.VectorObservationCount;
            bs.FindProperty("m_BrainParameters.NumStackedVectorObservations").intValue = 1;
            bs.ApplyModifiedPropertiesWithoutUndo();

            var so = new SerializedObject(a);
            so.FindProperty("goalReward").floatValue = 5f;
            so.FindProperty("fallReward").floatValue = -1f;
            so.FindProperty("obstacleReward").floatValue = obstaclePenalty;
            so.FindProperty("timeoutReward").floatValue = timeoutPenalty;
            so.FindProperty("timePenaltyPerSecond").floatValue = -0.005f;
            so.FindProperty("normalizeTimeByStart").boolValue = false;
            so.FindProperty("episodeTimeLimitSeconds").floatValue = 120f;
            so.FindProperty("wallContactPenalty").floatValue = -0.005f;
            so.FindProperty("useExplorationRewards").boolValue = false;
            so.FindProperty("useStageRewards").boolValue = true;
            so.FindProperty("fourStageRewards").boolValue = true;
            so.FindProperty("useRouteProgressReward").boolValue = true;
            so.FindProperty("routeProgressPerMeter").floatValue = routePerMeter;
            var focus = so.FindProperty("focusSpawnIndices");
            focus.arraySize = focusSpawns.Length;
            for (int i = 0; i < focusSpawns.Length; i++) focus.GetArrayElementAtIndex(i).intValue = focusSpawns[i];
            so.FindProperty("focusSpawnChance").floatValue = focusChance;
            so.ApplyModifiedPropertiesWithoutUndo();
            PrefabUtility.RecordPrefabInstancePropertyModifications(a);
            PrefabUtility.RecordPrefabInstancePropertyModifications(b);
        }
        EditorSceneManager.MarkSceneDirty(scene);
        EditorSceneManager.SaveScene(scene);
        return "Built " + Target + ": " + active + " environments, obstacles ON, behavior " + BehaviorName
            + ", route/m=" + routePerMeter + ", focus=[" + string.Join(",", focusSpawns) + "] x" + focusChance
            + ", obstacleAnimator=" + (physicsObstacles ? "Fixed(physics)" : "Normal")
            + ", template=" + (originalTemplate ? "original goal/tags" : "project prefab")
            + ", obstacle=" + obstaclePenalty + ", timeout=" + timeoutPenalty;
    }
}
