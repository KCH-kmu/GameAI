using System;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;
using Newtonsoft.Json.Linq;

// Evaluation only. No trainer connection; every agent is InferenceOnly.
[InitializeOnLoad]
public static class MazeFiniteValidation
{
    const string Key="MazeFiniteValidation",Root="Diagnostics/FiniteRollout",Temp="Assets/AIG-Works/MazeProject/Scenes/MazeMatchedFinite.unity";
    static MazeFiniteValidation(){EditorApplication.update+=Tick;}
    public static string Start()
    {
        if(EditorApplication.isPlayingOrWillChangePlaymode||SessionState.GetBool(Key,false))throw new Exception("Busy");
        if(UnityEngine.SceneManagement.SceneManager.GetActiveScene().isDirty)throw new Exception("Save user scene first");
        var jobs=new JArray();
        foreach(string label in new[]{"before","candidate"}){
            foreach(string mode in new[]{"fixed","low","high"})for(int repeat=0;repeat<2;repeat++)jobs.Add(new JObject{{"kind","local"},{"label",label},{"mode",mode},{"repeat",repeat},{"seed",0},{"run","local-"+label+"-"+mode+"-r"+repeat}});
            foreach(string mode in new[]{"fixed","low","high"})foreach(int seed in mode=="fixed"?new[]{101}:new[]{101,202,303,404})jobs.Add(new JObject{{"kind","full"},{"label",label},{"mode",mode},{"repeat",0},{"seed",seed},{"run","full-"+label+"-"+mode+"-s"+seed}});
        }
        Directory.CreateDirectory(Root);if(File.Exists(Root+"/jobs.json"))throw new Exception("Existing run: do not overwrite evidence");
        File.WriteAllText(Root+"/jobs.json",jobs.ToString());SessionState.SetString(Key+"scene",UnityEngine.SceneManagement.SceneManager.GetActiveScene().path);
        SessionState.SetInt(Key+"index",0);SessionState.SetBool(Key+"running",false);SessionState.SetBool(Key,true);return "Queued "+jobs.Count+" inference-only jobs";
    }
    static void Finish(string status,string error=""){
        SessionState.SetBool(Key,false);SessionState.SetBool(Key+"running",false);
        EditorSceneManager.OpenScene(SessionState.GetString(Key+"scene","Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryPreview.unity"));
        AssetDatabase.DeleteAsset(Temp);Time.timeScale=1;
        File.WriteAllText(Root+"/status.json",new JObject{{"status",status},{"error",error},{"completed_jobs",SessionState.GetInt(Key+"index",0)},{"training_steps",0},{"restored_scene",UnityEngine.SceneManagement.SceneManager.GetActiveScene().path}}.ToString());
    }
    static void Tick(){
        if(!SessionState.GetBool(Key,false)||EditorApplication.isCompiling||EditorApplication.isUpdating||EditorApplication.isPlayingOrWillChangePlaymode)return;
        try{
            var jobs=JArray.Parse(File.ReadAllText(Root+"/jobs.json"));int index=SessionState.GetInt(Key+"index",0);
            if(SessionState.GetBool(Key+"running",false)){
                var previous=jobs[index];var dir=Root+"/"+(string)previous["run"];int expected=(string)previous["kind"]=="local"?20:64;
                if(!Directory.Exists(dir)||Directory.GetFiles(dir,"*.json").Length!=expected){Finish("failed","Incomplete job "+previous["run"]);return;}
                index++;SessionState.SetInt(Key+"index",index);SessionState.SetBool(Key+"running",false);
                File.WriteAllText(Root+"/progress.json",new JObject{{"completed",index},{"total",jobs.Count}}.ToString());
            }
            if(index==jobs.Count){Finish("complete");return;}
            Setup((JObject)jobs[index]);SessionState.SetBool(Key+"running",true);EditorApplication.isPlaying=true;
        }catch(Exception e){Finish("failed",e.ToString());}
    }
    static void Setup(JObject job){
        var scene=EditorSceneManager.OpenScene("Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryTraining.unity");EditorSceneManager.SaveScene(scene,Temp);
        var all=UnityEngine.Object.FindObjectsByType<FP_0000000_Agent>(FindObjectsInactive.Include,FindObjectsSortMode.None);if(all.Length!=64)throw new Exception("Expected 64 environments");
        bool local=(string)job["kind"]=="local";var held=(JArray)JObject.Parse(File.ReadAllText("Diagnostics/MatchedRecovery/split-manifest.json"))["held_out"];
        foreach(var a in all){
            string name=a.transform.parent.name;int slot=name=="Environment"?0:int.Parse(name.Replace("Environment_",""));
            var item=local?held.FirstOrDefault(x=>(int)x["slot"]==slot):null;a.transform.parent.gameObject.SetActive(!local||item!=null);if(local&&item==null)continue;
            a.ForcedSpawnIndex=local?(int)item["spawn"]-1:slot%8;
            var b=a.GetComponent<BehaviorParameters>();b.BehaviorType=BehaviorType.InferenceOnly;
            var model=AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>("Assets/AIG-Works/MazeProject/Models/MazeFiniteRaw_"+job["label"]+".onnx");if(model==null)throw new Exception("Missing model");
            var so=new SerializedObject(b);so.FindProperty("m_Model").objectReferenceValue=model;so.FindProperty("m_DeterministicInference").boolValue=true;so.ApplyModifiedPropertiesWithoutUndo();
            var ao=new SerializedObject(a);if(Math.Abs(ao.FindProperty("episodeTimeLimitSeconds").floatValue-120)>0.01)throw new Exception("Unexpected episode limit");
            var c=a.gameObject.AddComponent<MazeMatchedRecovery>();c.OutputRoot=Root;c.Run=(string)job["run"];c.Label=(string)job["label"];c.NoiseMode=(string)job["mode"];c.Slot=slot;c.Repeat=(int)job["repeat"];c.Teacher=false;c.CompactFullStart=!local;
            c.NoiseSeed=local?(int)item["seed"]+c.Repeat*100000:(int)job["seed"]+slot*100000;c.CasePath=local?(string)item["file"]:"";
            PrefabUtility.RecordPrefabInstancePropertyModifications(a);PrefabUtility.RecordPrefabInstancePropertyModifications(b);
        }
        new GameObject("MatchedRunner").AddComponent<MazeMatchedRunner>();EditorSceneManager.SaveScene(scene);
    }
}
