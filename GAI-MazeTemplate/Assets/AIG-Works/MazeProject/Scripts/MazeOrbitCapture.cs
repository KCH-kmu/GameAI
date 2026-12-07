using UnityEngine;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Demonstrations;
[DefaultExecutionOrder(200)]
public class MazeOrbitCapture:MonoBehaviour
{
 public int Variant;FP_0000000_Agent a;MazeDemonstrationTeacher t;DemonstrationRecorder r;float elapsed,inRegion,terminal=-1;bool handed;
 void Start(){a=GetComponent<FP_0000000_Agent>();t=GetComponent<MazeDemonstrationTeacher>();r=GetComponent<DemonstrationRecorder>();Time.timeScale=5;}
 void FixedUpdate(){elapsed+=Time.fixedDeltaTime;var p=transform.localPosition;
 bool region=(p.x>-17&&p.x<-13&&p.z>-7&&p.z<1)||(p.x>3&&p.x<6&&p.z>-.5f&&p.z<3);
 inRegion=region?inRegion+Time.fixedDeltaTime:0;
 if(!handed&&inRegion>2f+(Variant%8)*.25f){GetComponent<BehaviorParameters>().BehaviorType=BehaviorType.HeuristicOnly;t.enabled=true;t.BeginRecovery(transform.position);r.Record=true;handed=true;
 System.IO.Directory.CreateDirectory("Diagnostics/OrbitHandoffs");System.IO.File.WriteAllText("Diagnostics/OrbitHandoffs/"+r.DemonstrationName+".json",Newtonsoft.Json.JsonConvert.SerializeObject(new{spawn=a.ForcedSpawnIndex+1,x=p.x,z=p.z,inRegion=inRegion}));}
 if(a.GoalsReached+a.Falls>0&&terminal<0)terminal=Time.fixedTime;
 if((terminal>=0&&Time.fixedTime-terminal>.24f)||elapsed>210){r.Record=false;r.Close();System.IO.Directory.CreateDirectory("Diagnostics/OrbitOutcomes");System.IO.File.WriteAllText("Diagnostics/OrbitOutcomes/"+r.DemonstrationName+".json",Newtonsoft.Json.JsonConvert.SerializeObject(new{spawn=a.ForcedSpawnIndex+1,outcome=a.LastOutcome,handed=handed}));transform.parent.gameObject.SetActive(false);}
 }
}
