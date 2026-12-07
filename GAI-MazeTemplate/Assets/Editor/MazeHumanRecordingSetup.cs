using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;
public static class MazeHumanRecordingSetup
{
    public const string ScenePath="Assets/AIG-Works/MazeProject/Scenes/MazeHumanRecording.unity";
    [MenuItem("Maze/Human Recording/Open Recorder Scene")]
    public static void Open(){
        if(EditorApplication.isPlayingOrWillChangePlaymode)throw new System.InvalidOperationException("Stop Play mode before opening recorder");
        if(System.IO.File.Exists(ScenePath)){EditorSceneManager.OpenScene(ScenePath);return;}
        var scene=EditorSceneManager.OpenScene("Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryPreview.unity");EditorSceneManager.SaveScene(scene,ScenePath);
        var a=Object.FindFirstObjectByType<FP_0000000_Agent>();a.ForcedSpawnIndex=0;a.MaxStep=0;
        var b=a.GetComponent<BehaviorParameters>();b.Model=null;b.BehaviorType=BehaviorType.HeuristicOnly;b.BrainParameters.VectorObservationSize=MazeExplorationMemory.VectorSize;
        a.gameObject.AddComponent<MazeExplorationMemory>();a.gameObject.AddComponent<MazeHumanRecorder>();
        var so=new SerializedObject(a);so.FindProperty("episodeTimeLimitSeconds").floatValue=0;so.FindProperty("timePenaltyPerSecond").floatValue=0;
        so.FindProperty("useStageRewards").boolValue=true;so.FindProperty("useExplorationRewards").boolValue=false;
        so.FindProperty("stationaryPenalty").floatValue=0;so.FindProperty("wallContactPenalty").floatValue=0;so.ApplyModifiedPropertiesWithoutUndo();
        var obstacles=a.transform.parent.Find("Obstacles");if(obstacles!=null)obstacles.gameObject.SetActive(false);
        var camera=Camera.main;camera.transform.position=a.transform.parent.position+new Vector3(0,70,0);camera.transform.rotation=Quaternion.Euler(90,0,0);camera.orthographic=true;camera.orthographicSize=36;
        PrefabUtility.RecordPrefabInstancePropertyModifications(a);PrefabUtility.RecordPrefabInstancePropertyModifications(b);
        EditorSceneManager.SaveScene(scene);Selection.activeGameObject=a.gameObject;
    }
}
