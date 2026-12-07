using System;
using System.IO;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;
using Newtonsoft.Json.Linq;

// Paired inference only. No final holdout states, teacher, or trainer connection.
[InitializeOnLoad]
public static class MazeTeacherCollection
{
    const string Key="MazeTeacherCollection", Root="Diagnostics/TeacherCollection";
    const string Temp="Assets/AIG-Works/MazeProject/Scenes/MazeMatchedTeacherCollection.unity";
    static MazeTeacherCollection(){EditorApplication.update+=Tick;}
    public static string Start(string plan)
    {
        if(EditorApplication.isPlayingOrWillChangePlaymode || SessionState.GetBool(Key,false))throw new Exception("Busy");
        if(UnityEngine.SceneManagement.SceneManager.GetActiveScene().isDirty)throw new Exception("Unsaved scene");
        if(!File.Exists(Root+"/"+plan))throw new Exception("Missing prepared jobs");
        SessionState.SetString(Key+"plan",plan);
        if(File.Exists(Root+"/"+plan+".status.json"))throw new Exception("Do not overwrite evidence");
        SessionState.SetString(Key+"scene","Assets/AIG-Works/MazeProject/Scenes/MazeHumanRecoveredPreview.unity");
        SessionState.SetInt(Key+"index",0);SessionState.SetBool(Key+"running",false);SessionState.SetBool(Key,true);
        return "Queued prepared inference collection plan: "+plan;
    }
    static void Finish(string status,string error="")
    {
        SessionState.SetBool(Key,false);SessionState.SetBool(Key+"running",false);
        EditorSceneManager.OpenScene(SessionState.GetString(Key+"scene","Assets/AIG-Works/MazeProject/Scenes/MazeHumanRecoveredPreview.unity"));
        AssetDatabase.DeleteAsset(Temp);Time.timeScale=1;
        File.WriteAllText(Root+"/"+SessionState.GetString(Key+"plan", "")+".status.json",new JObject{{"status",status},{"error",error},{"completed",SessionState.GetInt(Key+"index",0)},{"training_steps",0}}.ToString());
    }
    static void Tick()
    {
        if(!SessionState.GetBool(Key,false)||EditorApplication.isCompiling||EditorApplication.isUpdating||EditorApplication.isPlayingOrWillChangePlaymode)return;
        try{
            var jobs=JArray.Parse(File.ReadAllText(Root+"/"+SessionState.GetString(Key+"plan", "")));int index=SessionState.GetInt(Key+"index",0);
            if(SessionState.GetBool(Key+"running",false)){
                string folder=Root+"/"+(string)jobs[index]["run"];
                if(!Directory.Exists(folder)||Directory.GetFiles(folder,"*.json").Length!=((int?)jobs[index]["expected"]??64)){Finish("failed","Incomplete inference job");return;}
                index++;SessionState.SetInt(Key+"index",index);SessionState.SetBool(Key+"running",false);
                File.WriteAllText(Root+"/"+SessionState.GetString(Key+"plan", "")+".progress.json",new JObject{{"completed",index},{"total",jobs.Count}}.ToString());
            }
            if(index==jobs.Count){Finish("complete");return;}
            Setup((JObject)jobs[index]);SessionState.SetBool(Key+"running",true);EditorApplication.isPlaying=true;
        }catch(Exception ex){Finish("failed",ex.ToString());}
    }
    // Puts one evaluation copy back to the MazeProject.unitypackage values:
    // Goal = invisible 1m BoxCollider (not trigger) at y=1, scale 1; spinning bar meshes ("Cube" under Obstacles) Untagged.
    // Swap the stock 360 ray sensor for GAI_FP_5973377_RaySensor with identical settings (same name, rays, tags, stacks).
    public static void UseParentTagRaySensor(GameObject agent)
    {
        var old=agent.GetComponent<Unity.MLAgents.Sensors.RayPerceptionSensorComponent3D>();
        if(old==null||old is GAI_FP_5973377_RaySensor)return;
        var json=EditorJsonUtility.ToJson(old);
        UnityEngine.Object.DestroyImmediate(old);
        var neu=agent.AddComponent<GAI_FP_5973377_RaySensor>();
        EditorJsonUtility.FromJsonOverwrite(json,neu);
    }
    public static void RestoreOriginalTemplate(Transform env,bool keepObstacleTags=false)
    {
        var goal=env.Find("Goal");if(goal==null)throw new Exception("Missing Goal");
        var lp=goal.localPosition;goal.localPosition=new Vector3(lp.x,1f,lp.z);goal.localScale=Vector3.one;
        var renderer=goal.GetComponent<Renderer>();if(renderer!=null)renderer.enabled=false;
        foreach(var c in goal.GetComponents<Collider>())if(!(c is BoxCollider))UnityEngine.Object.DestroyImmediate(c);
        var box=goal.GetComponent<BoxCollider>();if(box==null)box=goal.gameObject.AddComponent<BoxCollider>();
        box.enabled=true;box.isTrigger=false;box.size=Vector3.one;box.center=Vector3.zero;
        if(!keepObstacleTags)foreach(var t in env.Find("Obstacles").GetComponentsInChildren<Transform>(true))
            if(t.name=="Cube"&&t.CompareTag("obstacle"))t.tag="Untagged";
    }
    static void Setup(JObject job)
    {
        var scene=EditorSceneManager.OpenScene("Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryTraining.unity");
        EditorSceneManager.SaveScene(scene,Temp);
        var all=UnityEngine.Object.FindObjectsByType<FP_0000000_Agent>(FindObjectsInactive.Include,FindObjectsSortMode.None);
        if(all.Length!=64)throw new Exception("Expected 64 environments");
        foreach(var a in all){
            string name=a.transform.parent.name;int slot=name=="Environment"?0:int.Parse(name.Replace("Environment_",""));
            var entry=job["entries"][slot]; if((bool?)entry["skip"]==true){a.transform.parent.gameObject.SetActive(false);continue;} a.ForcedSpawnIndex=(int)entry["spawn"]-1;
            if((bool?)entry["original_env"]==true)RestoreOriginalTemplate(a.transform.parent,(bool?)entry["keep_obstacle_tags"]==true);
            if((bool?)entry["parent_tag_sensor"]==true)UseParentTagRaySensor(a.gameObject);
            bool plain=(bool?)entry["plain"]==true; // standard 14-observation models (MazeObstacle runs): no memory component
            if(!plain)a.gameObject.AddComponent<MazeExplorationMemory>();
            if((bool?)entry["obstacles"]==true){
                var obstacles=a.transform.parent.Find("Obstacles");if(obstacles==null)throw new Exception("Missing Obstacles");
                obstacles.gameObject.SetActive(true);
                var phase=obstacles.GetComponent<MazeObstaclePhase>();if(phase==null)phase=obstacles.gameObject.AddComponent<MazeObstaclePhase>();
                phase.Phase=(float?)entry["obstacle_phase"]??0f;
            }
            var b=a.GetComponent<BehaviorParameters>();b.BehaviorType=BehaviorType.InferenceOnly;b.BrainParameters.VectorObservationSize=plain?FP_0000000_Agent.VectorObservationCount:242;
            if((bool?)entry["recovery_lifecycle"]==true){var lifecycle=a.gameObject.AddComponent<MazeRecoveryLifecycle>();lifecycle.UseProgressWindow=(bool?)entry["progress_window"]??false;b.BrainParameters.VectorObservationSize=243;}
            var so=new SerializedObject(b);
            so.FindProperty("m_Model").objectReferenceValue=AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(((string)entry["model"]));
            if(so.FindProperty("m_Model").objectReferenceValue==null)throw new Exception("Missing model");
            so.FindProperty("m_DeterministicInference").boolValue=true;so.ApplyModifiedPropertiesWithoutUndo();
            var ao=new SerializedObject(a);ao.FindProperty("useStageRewards").boolValue=true;ao.ApplyModifiedPropertiesWithoutUndo();
            ao.FindProperty("fourStageRewards").boolValue=(bool?)entry["four_stage"]??false;ao.ApplyModifiedPropertiesWithoutUndo();
            if(Math.Abs(ao.FindProperty("episodeTimeLimitSeconds").floatValue-120)>.01)throw new Exception("Changed episode limit");
            var c=a.gameObject.AddComponent<MazeMatchedRecovery>();c.OutputRoot=Root;c.Run=(string)job["run"];c.Label=(string)entry["label"];c.NoiseMode=(string)entry["mode"];
            c.Slot=slot;c.NoiseSeed=(int)entry["seed"];c.CompactFullStart=(bool?)entry["compact"]??false;c.Teacher=false;c.CasePath=(string)entry["case"];c.Repeat=(int)entry["repeat"];
            c.NativeSigma=new Vector2(0.336045742f,0.334872007f);
            PrefabUtility.RecordPrefabInstancePropertyModifications(a);PrefabUtility.RecordPrefabInstancePropertyModifications(b);
        }
        var runner=new GameObject("StageAuditRunner").AddComponent<MazeMatchedRunner>();
        runner.Scale=(float?)job["time_scale"]??25f; // obstacle animators update per rendered frame, so 1x matches real play
        EditorSceneManager.SaveScene(scene);
    }
}



