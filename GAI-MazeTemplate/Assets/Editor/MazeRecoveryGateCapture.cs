using System;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;
using Newtonsoft.Json.Linq;
[InitializeOnLoad]
public static class MazeRecoveryGateCapture
{
 const string Key="MazeRecoveryGateCapture",Root="Diagnostics/RecoveryGate",Temp="Assets/AIG-Works/MazeProject/Scenes/MazeMatchedGateCapture.unity";
 static MazeRecoveryGateCapture(){EditorApplication.update+=Tick;}
 public static string Start(string stage){
  if(EditorApplication.isPlayingOrWillChangePlaymode||SessionState.GetBool(Key,false))throw new Exception("Busy");
  if(UnityEngine.SceneManagement.SceneManager.GetActiveScene().isDirty)throw new Exception("Unsaved scene");
  if(File.Exists(Root+"/"+stage+"-status.json"))throw new Exception("Completed stage cannot be overwritten");
  SessionState.SetString(Key+"stage",stage);SessionState.SetString(Key+"scene",UnityEngine.SceneManagement.SceneManager.GetActiveScene().path);SessionState.SetInt(Key+"index",0);SessionState.SetBool(Key+"running",false);SessionState.SetBool(Key,true);return "Queued "+stage;
 }
 static void Finish(string status,string error=""){
  SessionState.SetBool(Key,false);SessionState.SetBool(Key+"running",false);EditorSceneManager.OpenScene(SessionState.GetString(Key+"scene","Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryPreview.unity"));AssetDatabase.DeleteAsset(Temp);Time.timeScale=1;
  File.WriteAllText(Root+"/"+SessionState.GetString(Key+"stage","")+"-status.json",new JObject{{"status",status},{"error",error},{"completed",SessionState.GetInt(Key+"index",0)},{"training_steps",0}}.ToString());
 }
 static void Tick(){
  if(!SessionState.GetBool(Key,false)||EditorApplication.isCompiling||EditorApplication.isUpdating||EditorApplication.isPlayingOrWillChangePlaymode)return;
  try{string stage=SessionState.GetString(Key+"stage","");var jobs=JArray.Parse(File.ReadAllText(Root+"/"+stage+"-jobs.json"));int index=SessionState.GetInt(Key+"index",0);
   if(SessionState.GetBool(Key+"running",false)){
    var j=jobs[index];string dir=(string)j["output_root"]+"/"+(string)j["run"];
    if(!Directory.Exists(dir)||Directory.GetFiles(dir,"*.json").Length!=((JArray)j["entries"]).Count){Finish("failed","Incomplete "+j["run"]);return;}
    index++;SessionState.SetInt(Key+"index",index);SessionState.SetBool(Key+"running",false);File.WriteAllText(Root+"/"+stage+"-progress.json",new JObject{{"completed",index},{"total",jobs.Count}}.ToString());
   }
   if(index==jobs.Count){Finish("complete");return;}Setup((JObject)jobs[index]);SessionState.SetBool(Key+"running",true);EditorApplication.isPlaying=true;
  }catch(Exception e){Finish("failed",e.ToString());}
 }
 static void Setup(JObject job){
  var scene=EditorSceneManager.OpenScene("Assets/AIG-Works/MazeProject/Scenes/MazeRecoveryTraining.unity");EditorSceneManager.SaveScene(scene,Temp);
  var all=UnityEngine.Object.FindObjectsByType<FP_0000000_Agent>(FindObjectsInactive.Include,FindObjectsSortMode.None);if(all.Length!=64)throw new Exception("64 environments required");
  foreach(var a in all){string name=a.transform.parent.name;int slot=name=="Environment"?0:int.Parse(name.Replace("Environment_",""));var entry=((JArray)job["entries"]).FirstOrDefault(e=>(int)e["slot"]==slot);a.transform.parent.gameObject.SetActive(entry!=null);if(entry==null)continue;
   a.ForcedSpawnIndex=(int)entry["spawn"]-1;var b=a.GetComponent<BehaviorParameters>();b.BehaviorType=BehaviorType.InferenceOnly;
   var model=AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>("Assets/AIG-Works/MazeProject/Models/MazeFiniteRaw_"+job["model"]+".onnx");if(model==null)throw new Exception("Missing evaluation model");
   var so=new SerializedObject(b);so.FindProperty("m_Model").objectReferenceValue=model;so.FindProperty("m_DeterministicInference").boolValue=true;so.ApplyModifiedPropertiesWithoutUndo();
   var c=a.gameObject.AddComponent<MazeMatchedRecovery>();c.OutputRoot=(string)job["output_root"];c.Run=(string)job["run"];c.Label=(string)job["label"];c.NoiseMode=(string)job["mode"];c.Slot=slot;c.NoiseSeed=(int)entry["seed"];c.CasePath=(string)entry["case_path"]??"";c.Teacher=(bool)job["teacher"];c.CompactFullStart=false;
   PrefabUtility.RecordPrefabInstancePropertyModifications(a);PrefabUtility.RecordPrefabInstancePropertyModifications(b);
  }
  new GameObject("MatchedRunner").AddComponent<MazeMatchedRunner>();EditorSceneManager.SaveScene(scene);
 }
}
