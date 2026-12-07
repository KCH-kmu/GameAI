using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Policies;
using Newtonsoft.Json.Linq;

// ISOLATED DIAGNOSTIC SCENE ONLY. Raw-mean model + explicit logged Gaussian noise.
// Prefix playback reconstructs reachable cases; no playback/guidance after branch.
public class MazeMatchedRecovery : MonoBehaviour
{
    public string Run="discover",Label="before",NoiseMode="high",CasePath="",OutputRoot="Diagnostics/MatchedRecovery";
    public int NoiseSeed=101,Slot,Repeat;
    public bool Teacher;
    public Vector2 NativeSigma = new Vector2(1f/3f,1f/3f);
    public bool CompactFullStart;
    public float TeacherSpeed=0.6f;
    public bool Finished {get;private set;}
    FP_0000000_Agent agent;Rigidbody body;List<ISensor> sensors;MethodInfo setTarget;
    bool observed,branched,caseSaved;int decision;float slowSince=-1,branchTime,outsideSince=-1,escape=-1;int reentries;
    Vector2 center;Vector2 cached;JObject source;JArray prefix;
    List<object> rows=new List<object>();List<object> contacts=new List<object>();float contactTime;
    MazeDemonstrationTeacher teacher;
    float poseError,velocityError,observationError;
    string key;
    void Start(){
        if(!UnityEngine.SceneManagement.SceneManager.GetActiveScene().name.StartsWith("MazeMatched"))throw new InvalidOperationException("Diagnostic scene only");
        agent=GetComponent<FP_0000000_Agent>();body=GetComponent<Rigidbody>();agent.HoldTerminalForDiagnostics=true;
        sensors=(List<ISensor>)typeof(Agent).GetField("sensors",BindingFlags.NonPublic|BindingFlags.Instance).GetValue(agent);
        setTarget=typeof(ObservationWriter).GetMethods(BindingFlags.NonPublic|BindingFlags.Instance).First(m=>m.Name=="SetTarget"&&m.GetParameters().Length==3&&m.GetParameters()[1].ParameterType==typeof(ObservationSpec));
        key="S"+(agent.ForcedSpawnIndex+1)+"-N"+NoiseSeed+"-E"+Slot;
        if(!string.IsNullOrEmpty(CasePath)){source=JObject.Parse(System.IO.File.ReadAllText(CasePath));prefix=(JArray)source["prefix"];key=(string)source["case_id"]+"-R"+Repeat;center=new Vector2((float)source["center"][0],(float)source["center"][1]);}
    }
    public void Observed(){observed=true;}
    static uint Mix(uint x){unchecked{x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;}}
    Vector2 Gaussian(int i){uint a,b;unchecked{a=Mix((uint)NoiseSeed ^ ((uint)i*2+1)*0x9e3779b9);b=Mix((uint)NoiseSeed ^ ((uint)i*2+2)*0x9e3779b9);}double u=(a+.5)/4294967296.0,v=(b+.5)/4294967296.0;double r=Math.Sqrt(-2*Math.Log(u));return new Vector2((float)(r*Math.Cos(2*Math.PI*v)),(float)(r*Math.Sin(2*Math.PI*v)));}
    float[][] Observe(){var values=new List<float[]>();foreach(var sensor in sensors){var spec=sensor.GetObservationSpec();int n=1;for(int i=0;i<spec.Shape.Length;i++)n*=spec.Shape[i];var data=new float[n];var w=new ObservationWriter();setTarget.Invoke(w,new object[]{data,spec,0});sensor.Write(w);values.Add(data);}return values.ToArray();}
    Vector2[] Centers(){int s=agent.ForcedSpawnIndex+1;if(s==1)return new[]{new Vector2(-12,-5)};if(s==4)return new[]{new Vector2(6,5.5f),new Vector2(20,20.5f),new Vector2(4.5f,1.1f)};if(s==8)return new[]{new Vector2(20,-10.5f),new Vector2(-12,-5)};return new[]{new Vector2(11.9f,10.5f),new Vector2(6,5.5f),new Vector2(4.5f,1.1f)};}
    public void Apply(ActionBuffers actions){
        if(Finished)return;
        if(!observed){var repeated=actions.ContinuousActions;repeated[0]=cached.x;repeated[1]=cached.y;return;}observed=false;
        var obs=CompactFullStart&&source==null&&decision>0?new float[0][]:Observe();var p=transform.localPosition;var v=body.linearVelocity;float t=agent.DiagnosticEpisodeSeconds;
        Vector2 mean=new Vector2(actions.ContinuousActions[0],actions.ContinuousActions[1]);Vector2 z=Gaussian(decision);Vector2 sigma=NoiseMode=="fixed"?Vector2.zero:NoiseMode=="native"?NativeSigma:NoiseMode=="low"?new Vector2(.00299998559f,.00299998443f):new Vector2(.127817571f,.130441323f);
        Vector2 action=new Vector2(Mathf.Clamp(mean.x+z.x*sigma.x,-1,1),Mathf.Clamp(mean.y+z.y*sigma.y,-1,1));string phase="policy";
        if(source!=null && decision<prefix.Count){var a=prefix[decision]["action"];action=new Vector2((float)a[0],(float)a[1]);phase="prefix";}
        else if(source!=null){
            if(!branched){branched=true;branchTime=t;var snap=source["snapshot"];var pp=snap["position"];var vv=snap["velocity"];poseError=Vector3.Distance(p,new Vector3((float)pp[0],(float)pp[1],(float)pp[2]));velocityError=Vector3.Distance(v,new Vector3((float)vv[0],(float)vv[1],(float)vv[2]));var oo=snap["observations"];for(int i=0;i<obs.Length;i++){int expected=((JArray)oo[i]).Count;bool extraMode=i==1&&obs[i].Length==expected+1&&GetComponent<MazeRecoveryLifecycle>()!=null;if(obs[i].Length!=expected&&!extraMode)throw new InvalidOperationException("Observation shape mismatch");for(int j=0;j<expected;j++)observationError=Mathf.Max(observationError,Mathf.Abs(obs[i][j]-(float)oo[i][j]));}
                if(Teacher){GetComponent<BehaviorParameters>().BehaviorType=BehaviorType.HeuristicOnly;teacher=gameObject.AddComponent<MazeDemonstrationTeacher>();teacher.Speed=TeacherSpeed;teacher.BeginRecovery(body.position);}
            }
            phase=Teacher?"teacher_recovery":"model_recovery";
            if(Teacher){action=teacher.GetAction();sigma=Vector2.zero;}
            bool outside=Vector2.Distance(new Vector2(p.x,p.z),center)>1.5f;
            if(outside){if(outsideSince<0)outsideSince=t;if(escape<0&&t-outsideSince>=2)escape=outsideSince-branchTime;}
            else {if(outsideSince>=0)reentries++;outsideSince=-1;}
        }
        var applied=Vector2.ClampMagnitude(action,1f);
        var lifecycle=GetComponent<MazeRecoveryLifecycle>();
        var row=new{decision=decision,t=t,position=new[]{p.x,p.y,p.z},velocity=new[]{v.x,v.y,v.z},observations=obs,mean=new[]{mean.x,mean.y},gaussian=new[]{z.x,z.y},sigma=new[]{sigma.x,sigma.y},action=new[]{action.x,action.y},applied_movement=new[]{applied.x,applied.y},phase=phase,highest_stage=agent.HighestStage,stage_reward=agent.StageRewardTotal,contacts=contacts.ToArray(),contactAge=Time.fixedTime-contactTime,recovery_gain=lifecycle==null?0:lifecycle.Gain,recovery_phase=lifecycle==null?"Disabled":lifecycle.Phase,recovery_activations=lifecycle==null?0:lifecycle.Activations,recovery_releases=lifecycle==null?0:lifecycle.Releases,recovery_trigger=lifecycle==null?"None":lifecycle.TriggerReason,recovery_release_reason=lifecycle==null?"None":lifecycle.ReleaseReason};
        if(source==null&&!caseSaved){
            var local=new Vector2(p.x,p.z);var nearest=Centers().OrderBy(c=>Vector2.Distance(local,c)).First();
            bool slow=Vector2.Distance(local,nearest)<=1.5f&&new Vector2(v.x,v.z).magnitude<.3f&&action.magnitude>.1f;
            if(!slow)slowSince=-1;else if(slowSince<0)slowSince=t;
            else if(t-slowSince>=.6f){caseSaved=true;center=nearest;Write("cases/"+key,new{case_id=key,spawn=agent.ForcedSpawnIndex+1,seed=NoiseSeed,slot=Slot,environment=transform.parent.name,center=new[]{center.x,center.y},branch_decision=decision,branch_seconds=t,snapshot=row,prefix=rows.ToArray(),source_label=Label,noise=NoiseMode,reachable_from_spawn=true});}
        }
        rows.Add(row);decision++;cached=action;var output=actions.ContinuousActions;output[0]=action.x;output[1]=action.y;
    }
    void Write(string name,object value){var path=OutputRoot+"/"+name+".json";System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(path));System.IO.File.WriteAllText(path,Newtonsoft.Json.JsonConvert.SerializeObject(value));}
    public void Terminal(string outcome){if(Finished)return;Write(Run+"/"+key+"-"+Label+"-"+NoiseMode,new{case_id=key,spawn=agent.ForcedSpawnIndex+1,seed=NoiseSeed,slot=Slot,label=Label,mode=NoiseMode,teacher=Teacher,case_saved=caseSaved,branched=branched,outcome=outcome,seconds=agent.LastEpisodeSeconds,branch_seconds=branchTime,escape_seconds=escape<0?120:escape,reentries=reentries,pose_error=poseError,velocity_error=velocityError,observation_error=observationError,source_case=CasePath,stage_reward=agent.StageRewardTotal,highest_stage=agent.HighestStage,rows=rows});Finished=true;}
    void Update(){if(Finished)transform.parent.gameObject.SetActive(false);}
    void OnCollisionEnter(Collision c){Contact(c);}void OnCollisionStay(Collision c){Contact(c);}
    void Contact(Collision c){if(contactTime!=Time.fixedTime)contacts.Clear();contactTime=Time.fixedTime;foreach(var p in c.contacts)contacts.Add(new{name=c.collider.name,normal=new[]{p.normal.x,p.normal.y,p.normal.z},point=new[]{p.point.x-transform.parent.position.x,p.point.y-transform.parent.position.y,p.point.z-transform.parent.position.z}});}
}
