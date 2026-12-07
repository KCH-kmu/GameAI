using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;

// Recording-only component. Native observation[t] and teacher action[t], no shift.
[DefaultExecutionOrder(2000)]
public class MazeEntranceRecorder : MonoBehaviour
{
    public int Spawn,Variant;
    public string OutputRoot="Diagnostics/EntranceDemo10k/recordings";
    public bool Finished {get;private set;}
    bool observed;
    FP_0000000_Agent agent;
    readonly List<object> rows=new List<object>();
    void Start(){agent=GetComponent<FP_0000000_Agent>();
        if(GetComponent<BehaviorParameters>().BehaviorType!=BehaviorType.HeuristicOnly || GetComponent<MazeDemonstrationTeacher>()==null)
            throw new InvalidOperationException("Entrance recorder requires isolated teacher mode");}
    public void Observed(){observed=true;}
    public void Record(ActionBuffers actions)
    {
        if(Finished||!observed)return;observed=false;
        if(agent==null)agent=GetComponent<FP_0000000_Agent>();
        var sensors=(List<ISensor>)typeof(Agent).GetField("sensors",BindingFlags.NonPublic|BindingFlags.Instance).GetValue(agent);
        var target=typeof(ObservationWriter).GetMethods(BindingFlags.NonPublic|BindingFlags.Instance).First(m=>m.Name=="SetTarget"&&m.GetParameters().Length==3&&m.GetParameters()[1].ParameterType==typeof(ObservationSpec));
        var obs=new List<float[]>();
        foreach(var sensor in sensors){var spec=sensor.GetObservationSpec();int n=1;for(int i=0;i<spec.Shape.Length;i++)n*=spec.Shape[i];var data=new float[n];var writer=new ObservationWriter();target.Invoke(writer,new object[]{data,spec,0});sensor.Write(writer);obs.Add(data);}
        var p=transform.localPosition;var v=GetComponent<Rigidbody>().linearVelocity;
        rows.Add(new {t=agent.DiagnosticEpisodeSeconds,position=new[]{p.x,p.y,p.z},velocity=new[]{v.x,v.y,v.z},observations=obs,
            action=new[]{actions.ContinuousActions[0],actions.ContinuousActions[1]}});
    }
    void FixedUpdate(){if(Finished||agent==null)return;
        if(agent.HighestStage>=1)Finish("StageEntry");
        else if(agent.Falls>0||agent.Timeouts>0)Finish(agent.LastOutcome);
        else if(agent.DiagnosticEpisodeSeconds>90)Finish("RecordingTimeout");}
    void Finish(string outcome){if(Finished)return;Finished=true;
        var p=transform.localPosition;
        var result=new {spawn=Spawn,variant=Variant,outcome,seconds=agent.DiagnosticEpisodeSeconds,
            highest_stage=agent.HighestStage,stage_reward=agent.StageRewardTotal,end_position=new[]{p.x,p.y,p.z},rows,
            scope="First-entry prefix only, not a terminal goal or PPO transition",alignment="observation[t], action[t]"};
        System.IO.Directory.CreateDirectory(OutputRoot);
        System.IO.File.WriteAllText(OutputRoot+"/S"+Spawn+"V"+Variant+".json",Newtonsoft.Json.JsonConvert.SerializeObject(result));}
    void Update(){if(Finished)transform.parent.gameObject.SetActive(false);}
}

