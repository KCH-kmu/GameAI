using System;
using System.IO;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;
using Newtonsoft.Json.Linq;
public static class MazeIntegratedTrainingSetup
{
    const string Temp="Assets/AIG-Works/MazeProject/Scenes/MazeIntegratedTraining.unity";
    public static string Prepare(int round)
    {
        if(EditorApplication.isPlayingOrWillChangePlaymode)throw new Exception("Busy");
        if(UnityEngine.SceneManagement.SceneManager.GetActiveScene().isDirty)throw new Exception("Unsaved scene");
        var scene=EditorSceneManager.OpenScene("Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryTraining.unity");EditorSceneManager.SaveScene(scene,Temp);
        var refs=JObject.Parse(File.ReadAllText("Diagnostics/start-time-references.json"));
        var agents=UnityEngine.Object.FindObjectsByType<FP_0000000_Agent>(FindObjectsInactive.Include,FindObjectsSortMode.None);
        if(agents.Length!=64)throw new Exception("Expected64");
        int active=0;
        foreach(var a in agents){
            string name=a.transform.parent.name;int slot=name=="Environment"?0:int.Parse(name.Replace("Environment_",""));
            if(slot>=16){a.transform.parent.gameObject.SetActive(false);continue;}active++;
            a.ForcedSpawnIndex=slot%8;a.gameObject.AddComponent<MazeExplorationMemory>();
            if(a.GetComponent<MazeDemonstrationTeacher>()!=null||a.GetComponent<MazeMatchedRecovery>()!=null)throw new Exception("Unexpected teacher/diagnostic controller");
            var b=a.GetComponent<BehaviorParameters>();b.BehaviorType=BehaviorType.Default;b.BrainParameters.VectorObservationSize=242;
            var bs=new SerializedObject(b);bs.FindProperty("m_Model").objectReferenceValue=null;bs.FindProperty("m_DeterministicInference").boolValue=false;bs.ApplyModifiedPropertiesWithoutUndo();
            var so=new SerializedObject(a);so.FindProperty("useStageRewards").boolValue=true;
            so.FindProperty("timePenaltyPerSecond").floatValue=-.005f;so.FindProperty("normalizeTimeByStart").boolValue=true;
            so.FindProperty("medianTimeReferenceSeconds").floatValue=(float)refs["median_reference_seconds"];
            var ar=so.FindProperty("startTimeReferenceSeconds");ar.arraySize=8;for(int j=0;j<8;j++)ar.GetArrayElementAtIndex(j).floatValue=(float)refs["rows"][j]["reference_seconds"];
            if(Math.Abs(so.FindProperty("episodeTimeLimitSeconds").floatValue-120)>.01)throw new Exception("Episode limit changed");
            so.ApplyModifiedPropertiesWithoutUndo();PrefabUtility.RecordPrefabInstancePropertyModifications(a);PrefabUtility.RecordPrefabInstancePropertyModifications(b);
        }
        EditorSceneManager.SaveScene(scene);Application.runInBackground=true;Time.fixedDeltaTime=.02f;Time.timeScale=25;UnityEngine.Random.InitState(47100+round);
        return "Prepared "+active+" parallel TRAIN agents; no teacher; model directly controls motion";
    }
    public static string Restore(){if(EditorApplication.isPlayingOrWillChangePlaymode)throw new Exception("Stop first");EditorSceneManager.OpenScene("Assets/AIG-Works/MazeProject/Scenes/MazeHumanRecoveredPreview.unity");AssetDatabase.DeleteAsset(Temp);Time.timeScale=1;return "Original preview restored";}
}
