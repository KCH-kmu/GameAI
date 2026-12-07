using System;
using System.IO;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;
using Newtonsoft.Json.Linq;

// Paired inference only. No final holdout states, teacher, or trainer connection.
[InitializeOnLoad]
public static class MazeScratchValidation
{
    const string Key="MazeScratchValidation", Root="Diagnostics/StageScratch10k/rollout";
    const string Temp="Assets/AIG-Works/MazeProject/Scenes/MazeMatchedScratchEval.unity";
    static MazeScratchValidation(){EditorApplication.update+=Tick;}
    public static string Start()
    {
        if(EditorApplication.isPlayingOrWillChangePlaymode || SessionState.GetBool(Key,false))throw new Exception("Busy");
        if(UnityEngine.SceneManagement.SceneManager.GetActiveScene().isDirty)throw new Exception("Unsaved scene");
        Directory.CreateDirectory(Root);
        if(File.Exists(Root+"/jobs.json"))throw new Exception("Do not overwrite evidence");
        var jobs=new JArray();
        foreach(string label in new[]{"before","initial","trained"})foreach(string mode in (label=="before" ? new[]{"fixed","low","high"} : new[]{"fixed","low","high","native"}))
            jobs.Add(new JObject{{"label",label},{"mode",mode},{"run",label+"-"+mode}});
        File.WriteAllText(Root+"/jobs.json",jobs.ToString());
        SessionState.SetString(Key+"scene","Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryPreview.unity");
        SessionState.SetInt(Key+"index",0);SessionState.SetBool(Key+"running",false);SessionState.SetBool(Key,true);
        return "Queued 11 before/candidate inference jobs, 64 episodes each";
    }
    static void Finish(string status,string error="")
    {
        SessionState.SetBool(Key,false);SessionState.SetBool(Key+"running",false);
        EditorSceneManager.OpenScene(SessionState.GetString(Key+"scene","Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryPreview.unity"));
        AssetDatabase.DeleteAsset(Temp);Time.timeScale=1;
        File.WriteAllText(Root+"/status.json",new JObject{{"status",status},{"error",error},{"completed",SessionState.GetInt(Key+"index",0)},{"training_steps",0}}.ToString());
    }
    static void Tick()
    {
        if(!SessionState.GetBool(Key,false)||EditorApplication.isCompiling||EditorApplication.isUpdating||EditorApplication.isPlayingOrWillChangePlaymode)return;
        try{
            var jobs=JArray.Parse(File.ReadAllText(Root+"/jobs.json"));int index=SessionState.GetInt(Key+"index",0);
            if(SessionState.GetBool(Key+"running",false)){
                string folder=Root+"/"+(string)jobs[index]["run"];
                if(!Directory.Exists(folder)||Directory.GetFiles(folder,"*.json").Length!=64){Finish("failed","Incomplete inference job");return;}
                index++;SessionState.SetInt(Key+"index",index);SessionState.SetBool(Key+"running",false);
                File.WriteAllText(Root+"/progress.json",new JObject{{"completed",index},{"total",11}}.ToString());
            }
            if(index==jobs.Count){Finish("complete");return;}
            Setup((JObject)jobs[index]);SessionState.SetBool(Key+"running",true);EditorApplication.isPlaying=true;
        }catch(Exception ex){Finish("failed",ex.ToString());}
    }
    static void Setup(JObject job)
    {
        var scene=EditorSceneManager.OpenScene("Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryTraining.unity");
        EditorSceneManager.SaveScene(scene,Temp);
        var all=UnityEngine.Object.FindObjectsByType<FP_0000000_Agent>(FindObjectsInactive.Include,FindObjectsSortMode.None);
        if(all.Length!=64)throw new Exception("Expected 64 environments");
        foreach(var a in all){
            string name=a.transform.parent.name;int slot=name=="Environment"?0:int.Parse(name.Replace("Environment_",""));
            a.ForcedSpawnIndex=slot%8;
            var b=a.GetComponent<BehaviorParameters>();b.BehaviorType=BehaviorType.InferenceOnly;
            var so=new SerializedObject(b);
            so.FindProperty("m_Model").objectReferenceValue=AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(((string)job["label"]=="before" ? "Assets/AIG-Works/MazeProject/Models/MazeFiniteRaw_before.onnx" : "Assets/AIG-Works/MazeProject/Models/MazeScratch_"+(string)job["label"]+".onnx"));
            so.FindProperty("m_DeterministicInference").boolValue=true;so.ApplyModifiedPropertiesWithoutUndo();
            var ao=new SerializedObject(a);ao.FindProperty("useStageRewards").boolValue=true;ao.ApplyModifiedPropertiesWithoutUndo();
            if(Math.Abs(ao.FindProperty("episodeTimeLimitSeconds").floatValue-120)>.01)throw new Exception("Changed episode limit");
            var c=a.gameObject.AddComponent<MazeMatchedRecovery>();c.OutputRoot=Root;c.Run=(string)job["run"];c.Label=(string)job["label"];c.NoiseMode=(string)job["mode"];
            c.Slot=slot;c.NoiseSeed=101+slot*100000;c.CompactFullStart=true;c.Teacher=false;c.CasePath="";
            c.NativeSigma=(string)job["label"]=="initial"?new Vector2(0.333333343f,0.333333343f):new Vector2(0.334540963f,0.334219575f);
            PrefabUtility.RecordPrefabInstancePropertyModifications(a);PrefabUtility.RecordPrefabInstancePropertyModifications(b);
        }
        new GameObject("StageAuditRunner").AddComponent<MazeMatchedRunner>();EditorSceneManager.SaveScene(scene);
    }
}
