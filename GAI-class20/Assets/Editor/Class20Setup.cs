using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Demonstrations;

public static class Class20Setup
{
    [MenuItem("Class20/Prepare demonstration scene")]
    public static void Prepare()
    {
        var scene = EditorSceneManager.OpenScene("Assets/Scenes/PushBallSubmission.unity");
        foreach (var agent in Object.FindObjectsByType<PushBallAgent>(FindObjectsSortMode.None))
        {
            agent.UseCurriculum = false;
            agent.EasyStart = false;
            agent.ManualStage = 20;
            agent.FocusDirectPush = agent.FocusDistanceTwo = agent.FocusShortApproach = agent.FocusHoldAlignment = false;
            var probe = agent.GetComponent<PushBallDiagnosticProbe>();
            if (probe != null) probe.enabled = false;
            var behavior = agent.GetComponent<BehaviorParameters>();
            behavior.BehaviorType = BehaviorType.Default;
            var recorder = agent.GetComponent<DemonstrationRecorder>();
            if (recorder == null) recorder = agent.gameObject.AddComponent<DemonstrationRecorder>();
            recorder.Record = false;
            recorder.DemonstrationName = "PushBallDemo";
            recorder.DemonstrationDirectory = Application.dataPath + "/Demonstrations";
        }
        EditorSceneManager.SaveScene(scene, "Assets/Scenes/Class20Training.unity");
        foreach (var agent in Object.FindObjectsByType<PushBallAgent>(FindObjectsSortMode.None))
        {
            agent.GetComponent<BehaviorParameters>().BehaviorType = BehaviorType.HeuristicOnly;
            agent.GetComponent<DemonstrationRecorder>().Record = true;
            Selection.activeGameObject = agent.gameObject;
        }
        EditorSceneManager.SaveScene(scene, "Assets/Scenes/Class20Demonstration.unity");
        Debug.Log("CLASS20_READY: Manual recording scene prepared. Play and use arrow keys/WASD. Record >20 successful episodes, then stop.");
    }
}
