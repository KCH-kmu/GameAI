using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;
using Newtonsoft.Json.Linq;

public static class MazeHumanRecoverySetup
{
    public const string Scene="Assets/AIG-Works/MazeProject/Scenes/MazeHumanRecoveryRecording.unity";
    const string Plan="Assets/AIG-Works/MazeProject/Recording/HumanRecoveryScenarios.json";
    [MenuItem("Maze/Human Recording/Open Random Recovery Recorder")]
    public static void Open(){if(EditorApplication.isPlayingOrWillChangePlaymode)throw new Exception("Stop Play first");if(!File.Exists(Scene))Prepare();else EditorSceneManager.OpenScene(Scene);}
    public static string Prepare(){
        if(EditorApplication.isPlayingOrWillChangePlaymode||UnityEngine.SceneManagement.SceneManager.GetActiveScene().isDirty)throw new Exception("Editor must be stopped with saved scene");
        if(File.Exists(Scene))throw new Exception("Recovery scene already exists; do not overwrite");
        var scene=EditorSceneManager.OpenScene("Assets/AIG-Works/MazeProject/Scenes/MazeHumanRecording.unity");EditorSceneManager.SaveScene(scene,Scene);
        var a=UnityEngine.Object.FindFirstObjectByType<FP_0000000_Agent>();var env=a.transform.parent;var floor=env.Find("Maze/Ground").GetComponent<Collider>();
        var old=a.GetComponent<MazeHumanRecorder>();if(old!=null)UnityEngine.Object.DestroyImmediate(old);
        var preview=a.GetComponent<MazeCandidatePreviewControls>();if(preview!=null)UnityEngine.Object.DestroyImmediate(preview);
        if(a.GetComponent<MazeDemonstrationTeacher>()!=null||a.GetComponent<MazeMatchedRecovery>()!=null)throw new Exception("Unexpected controller");
        var bp=a.GetComponent<BehaviorParameters>();bp.Model=null;bp.BehaviorType=BehaviorType.HeuristicOnly;bp.BrainParameters.VectorObservationSize=242;a.MaxStep=0;
        if(a.GetComponent<MazeExplorationMemory>()==null)a.gameObject.AddComponent<MazeExplorationMemory>();
        var so=new SerializedObject(a);so.FindProperty("episodeTimeLimitSeconds").floatValue=0;so.FindProperty("timePenaltyPerSecond").floatValue=0;so.FindProperty("useStageRewards").boolValue=false;so.FindProperty("useExplorationRewards").boolValue=false;so.ApplyModifiedPropertiesWithoutUndo();
        Physics.SyncTransforms();var planner=new MazeRouteReward(env,floor,env.Find("Goal"),true,1.3f);var seeds=JArray.Parse(File.ReadAllText("Assets/AIG-Works/MazeProject/Recording/RecoveryStartSeeds.json"));var result=new JArray();
        foreach(JObject seed in seeds){
            var t=seed["position"];var start=env.TransformPoint(new Vector3((float)t[0],(float)t[1],(float)t[2]));Vector3 anchor=start;float best=float.PositiveInfinity;
            for(int x=-10;x<=10;x++)for(int z=-10;z<=10;z++){
                var q=start+new Vector3(x*.25f,0,z*.25f);if(planner.Distance(q)<0)continue;var delta=q-start;float len=delta.magnitude;
                if(len>=best)continue;bool blocked=len>.01f&&Physics.SphereCastAll(start,.45f,delta.normalized,len,~0,QueryTriggerInteraction.Ignore).Any(h=>h.collider.CompareTag("wall")&&h.collider.transform.IsChildOf(env));if(blocked)continue;best=len;anchor=q;
            }
            if(float.IsInfinity(best))throw new Exception("No safe exit anchor: "+seed["id"]);
            var path=planner.Path(anchor);Vector3 last=anchor,target=anchor;float left=6;
            foreach(var raw in path){var q=new Vector3(raw.x,start.y,raw.z);float len=Vector3.Distance(last,q);if(len>=left){target=Vector3.Lerp(last,q,left/len);left=0;break;}left-=len;last=q;target=q;}
            if(Vector2.Distance(new Vector2(start.x,start.z),new Vector2(target.x,target.z))<2)throw new Exception("Checkpoint too close: "+seed["id"]);
            RaycastHit hit;if(!floor.Raycast(new Ray(target+Vector3.up*3,Vector3.down),out hit,8))throw new Exception("Checkpoint outside floor");
            target.y=hit.point.y+.12f;var local=env.InverseTransformPoint(target);var localStart=env.InverseTransformPoint(start);
            result.Add(new JObject{{"id",seed["id"]},{"spawn",seed["spawn"]},{"start",new JArray(localStart.x,localStart.y,localStart.z)},{"checkpoint",new JArray(local.x,local.y,local.z)},{"source",seed["source"]},{"source_decision",seed["source_decision"]},{"type",seed["type"]},{"checkpoint_route_length",6-left},{"anchor_distance",best},{"goal_mode","original_goal_observation_with_visual_recovery_checkpoint"}});
        }
        File.WriteAllText(Plan,result.ToString());AssetDatabase.ImportAsset(Plan,ImportAssetOptions.ForceUpdate);
        var marker=GameObject.CreatePrimitive(PrimitiveType.Cylinder);marker.name="RecoveryCheckpoint";marker.transform.SetParent(env,false);marker.layer=2;marker.transform.localScale=new Vector3(1.3f,.10f,1.3f);UnityEngine.Object.DestroyImmediate(marker.GetComponent<Collider>());
        var material=new Material(Shader.Find("Universal Render Pipeline/Lit")??Shader.Find("Standard"));material.color=Color.yellow;AssetDatabase.CreateAsset(material,"Assets/AIG-Works/MazeProject/Recording/RecoveryCheckpoint.mat");marker.GetComponent<Renderer>().sharedMaterial=material;
        // Hide only original visual; original goal collider/tag and sensor target remain unchanged.
        foreach(var renderer in env.Find("Goal").GetComponentsInChildren<Renderer>())renderer.enabled=false;
        var recorder=a.gameObject.AddComponent<MazeHumanRecoveryRecorder>();recorder.Scenarios=AssetDatabase.LoadAssetAtPath<TextAsset>(Plan);recorder.Checkpoint=marker.transform;
        var first=result[0];marker.transform.localPosition=new Vector3((float)first["checkpoint"][0],(float)first["checkpoint"][1],(float)first["checkpoint"][2]);
        var cam=Camera.main;cam.transform.rotation=Quaternion.Euler(90,0,0);cam.orthographic=true;
        PrefabUtility.RecordPrefabInstancePropertyModifications(a);PrefabUtility.RecordPrefabInstancePropertyModifications(bp);EditorSceneManager.MarkSceneDirty(scene);EditorSceneManager.SaveScene(scene);Selection.activeGameObject=a.gameObject;
        return "Created17 reachable random failure scenarios; human-only checkpoint recorder; original goals unchanged.";
    }
}
