using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Newtonsoft.Json.Linq;

// Isolated recording only: replay an actual policy prefix, then physically escape.
public class MazeWallRecoveryRecorder:MonoBehaviour
{
    public string CasePath;
    public string OutputRoot="Diagnostics/WallRecovery10k/recordings";
    public int Spawn,Variant;
    public float TeacherSpeed=.55f;
    public bool Finished {get;private set;}
    FP_0000000_Agent agent;JObject source;JArray prefix;
    bool observed,branched;int decision;Vector2 cached;
    MazeDemonstrationTeacher teacher;
    float poseError,velocityError,branchTime;
    readonly List<object> rows=new List<object>();
    void Start(){
        if(!UnityEngine.SceneManagement.SceneManager.GetActiveScene().name.StartsWith("MazeMatchedWallRecording"))throw new InvalidOperationException("Recording scene only");
        agent=GetComponent<FP_0000000_Agent>();agent.HoldTerminalForDiagnostics=true;
        source=JObject.Parse(System.IO.File.ReadAllText(CasePath));prefix=(JArray)source["prefix"];
    }
    public void Observed(){observed=true;}
    float[][] Observe(){
        var sensors=(List<ISensor>)typeof(Agent).GetField("sensors",BindingFlags.NonPublic|BindingFlags.Instance).GetValue(agent);
        var set=typeof(ObservationWriter).GetMethods(BindingFlags.NonPublic|BindingFlags.Instance).First(m=>m.Name=="SetTarget"&&m.GetParameters().Length==3&&m.GetParameters()[1].ParameterType==typeof(ObservationSpec));
        var values=new List<float[]>();foreach(var sensor in sensors){var spec=sensor.GetObservationSpec();int n=1;for(int i=0;i<spec.Shape.Length;i++)n*=spec.Shape[i];var data=new float[n];var writer=new ObservationWriter();set.Invoke(writer,new object[]{data,spec,0});sensor.Write(writer);values.Add(data);}return values.ToArray();
    }
    public void Apply(ActionBuffers actions){
        if(Finished)return;
        var output=actions.ContinuousActions;
        if(!observed){output[0]=cached.x;output[1]=cached.y;return;}observed=false;
        var obs=Observe();var p=transform.localPosition;var v=GetComponent<Rigidbody>().linearVelocity;
        Vector2 a;string phase;
        if(decision<prefix.Count){var x=prefix[decision]["action"];a=new Vector2((float)x[0],(float)x[1]);phase="replay";}
        else{
            if(!branched){branched=true;branchTime=agent.DiagnosticEpisodeSeconds;
                var snap=source["snapshot"];var pp=snap["position"];var vv=snap["velocity"];
                poseError=Vector3.Distance(p,new Vector3((float)pp[0],(float)pp[1],(float)pp[2]));velocityError=Vector3.Distance(v,new Vector3((float)vv[0],(float)vv[1],(float)vv[2]));
                if(poseError>.03f||velocityError>.1f){Finish("ReplayMismatch");return;}
                GetComponent<BehaviorParameters>().BehaviorType=BehaviorType.HeuristicOnly;
                teacher=gameObject.AddComponent<MazeDemonstrationTeacher>();teacher.Speed=TeacherSpeed;teacher.BeginRecovery(transform.position);
            }
            a=teacher.GetAction();phase="recovery";
        }
        rows.Add(new{t=agent.DiagnosticEpisodeSeconds,position=new[]{p.x,p.y,p.z},velocity=new[]{v.x,v.y,v.z},observations=obs,action=new[]{a.x,a.y},phase});
        decision++;cached=a;output[0]=a.x;output[1]=a.y;
    }
    void FixedUpdate(){if(Finished||agent==null)return;
        if(agent.HighestStage>=1)Finish("StageEntry");
        else if(agent.Falls>0)Finish("Fall");
        else if(agent.Timeouts>0||agent.DiagnosticEpisodeSeconds>100)Finish("Timeout");
    }
    void Finish(string outcome){if(Finished)return;Finished=true;
        System.IO.Directory.CreateDirectory(OutputRoot);
        System.IO.File.WriteAllText(OutputRoot+"/S"+Spawn+"V"+Variant+".json",Newtonsoft.Json.JsonConvert.SerializeObject(new{spawn=Spawn,variant=Variant,outcome,seconds=agent.DiagnosticEpisodeSeconds,highest_stage=agent.HighestStage,stage_reward=agent.StageRewardTotal,branched,branch_seconds=branchTime,pose_error=poseError,velocity_error=velocityError,source_case=CasePath,rows}));
    }
    void Update(){if(Finished)transform.parent.gameObject.SetActive(false);}
}
