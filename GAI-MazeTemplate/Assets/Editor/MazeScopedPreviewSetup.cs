using System;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;

public static class MazeScopedPreviewSetup
{
    public const string Original="Assets/AIG-Works/MazeProject/Scenes/MazeHumanRecoveredPreview.unity";
    public const string Preview="Assets/AIG-Works/MazeProject/Scenes/MazeScopedCandidatePreview.unity";
    public static string Prepare()
    {
        if(EditorApplication.isPlayingOrWillChangePlaymode)throw new Exception("Stop Play before setup.");
        if(UnityEngine.SceneManagement.SceneManager.GetActiveScene().isDirty)throw new Exception("Unsaved scene: preserve edits before setup.");
        if(AssetDatabase.LoadAssetAtPath<SceneAsset>(Preview)!=null)throw new Exception("Preview already exists; do not overwrite.");
        var scene=EditorSceneManager.OpenScene(Original);
        var agents=UnityEngine.Object.FindObjectsByType<FP_0000000_Agent>(FindObjectsInactive.Include,FindObjectsSortMode.None);
        if(agents.Length!=1)throw new Exception("Expected one preview agent.");
        if(!EditorSceneManager.SaveScene(scene,Preview))throw new Exception("Cannot create preview copy.");
        var a=agents[0];var b=a.GetComponent<BehaviorParameters>();
        if(a.GetComponent<MazeMatchedRecovery>()!=null||a.GetComponent<MazeDemonstrationTeacher>()!=null)throw new Exception("Unexpected diagnostic/teacher component.");
        b.BehaviorType=BehaviorType.InferenceOnly;b.BrainParameters.VectorObservationSize=242;
        var model=AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>("Assets/AIG-Works/MazeProject/Models/MazeScopedPreview.onnx");
        if(model==null)throw new Exception("Preview model not imported.");
        var bs=new SerializedObject(b);bs.FindProperty("m_Model").objectReferenceValue=model;bs.FindProperty("m_DeterministicInference").boolValue=true;bs.ApplyModifiedPropertiesWithoutUndo();
        a.ForcedSpawnIndex=5;a.HoldTerminalForDiagnostics=false;
        var so=new SerializedObject(a);so.FindProperty("episodeTimeLimitSeconds").floatValue=120;so.FindProperty("useStageRewards").boolValue=true;so.ApplyModifiedPropertiesWithoutUndo();
        if(a.GetComponent<MazeExplorationMemory>()==null)a.gameObject.AddComponent<MazeExplorationMemory>();
        a.gameObject.AddComponent<MazeCandidatePreviewControls>();
        PrefabUtility.RecordPrefabInstancePropertyModifications(a);PrefabUtility.RecordPrefabInstancePropertyModifications(b);
        EditorSceneManager.MarkSceneDirty(scene);EditorSceneManager.SaveScene(scene);
        Time.timeScale=1;Time.fixedDeltaTime=.02f;Application.runInBackground=true;
        Selection.activeGameObject=a.gameObject;
        return "Saved separate deterministic candidate preview; start6; original untouched.";
    }
    [MenuItem("Maze/Preview/Open Validated Candidate")]
    public static void OpenCandidate(){Open(Preview);}
    [MenuItem("Maze/Preview/Open Original Model")]
    public static void OpenOriginal(){Open(Original);}
    static void Open(string path)
    {
        if(EditorApplication.isPlayingOrWillChangePlaymode){Debug.LogWarning("Stop Play before switching preview scenes.");return;}
        if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())return;
        EditorSceneManager.OpenScene(path);Time.timeScale=1;
    }
}
