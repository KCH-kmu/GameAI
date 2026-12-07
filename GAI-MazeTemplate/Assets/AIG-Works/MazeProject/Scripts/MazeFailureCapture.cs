using System;
using System.Collections.Generic;
using System.Reflection;
using System.Linq;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Demonstrations;

// Recording-scene-only observer. Teacher is attached only after a policy timeout.
[DefaultExecutionOrder(100)]
public class MazeFailureCapture : MonoBehaviour
{
    public int Seed=101,Trial;
    public string RunLabel="prep101",ModelHash="",ModelName="MazeDirectionRepair100kHighNoise";
    public bool RecoverTimeout=true;
    public bool RecoverLocalStall;
    public Vector2 StallCenter;
    public float StallRadius=1.5f,StallSpeed=.4f,StallDuration=.6f;
    float stallStarted=-1;
    public bool Finished {get;private set;}
    public string PolicyOutcome {get;private set;}
    public string RecoveryOutcome {get;private set;}
    public string DemoName {get;private set;}
    public int DecisionRows {get;private set;}
    FP_0000000_Agent agent; Rigidbody body; bool observed,recovering,pendingRecovery,pendingFinish;
    List<object> recovery=new List<object>();Queue<object> history=new Queue<object>();
    List<ISensor> sensors;MethodInfo setTarget;DemonstrationRecorder recorder;
    List<object> contacts=new List<object>();float contactTime;
    string initialModel;Vector3 failurePosition;int decisionIndex;
    void Start(){agent=GetComponent<FP_0000000_Agent>();body=GetComponent<Rigidbody>();
        var behavior=GetComponent<BehaviorParameters>();var actual=typeof(BehaviorParameters).GetProperty("Model").GetValue(behavior) as UnityEngine.Object;
        if(behavior.BehaviorType!=BehaviorType.InferenceOnly||actual==null||actual.name!=ModelName||agent.ForcedSpawnIndex<0)throw new InvalidOperationException("Recording requires verified model inference and a forced spawn.");
        agent.HoldTerminalForDiagnostics=true;initialModel=actual.name;
        sensors=(List<ISensor>)typeof(Agent).GetField("sensors",BindingFlags.NonPublic|BindingFlags.Instance).GetValue(agent);
        setTarget=typeof(ObservationWriter).GetMethods(BindingFlags.NonPublic|BindingFlags.Instance).First(m=>m.Name=="SetTarget"&&m.GetParameters().Length==3&&m.GetParameters()[1].ParameterType==typeof(ObservationSpec));}
    public void ObservationCollected(){observed=true;}
    public void ActionReceived(ActionBuffers actions)
    {
        if(!observed||agent==null||Finished)return;observed=false;
        var observations=new List<float[]>();var names=new List<string>();
        foreach(var s in sensors){var spec=s.GetObservationSpec();int size=1;for(int i=0;i<spec.Shape.Length;i++)size*=spec.Shape[i];var values=new float[size];var writer=new ObservationWriter();setTarget.Invoke(writer,new object[]{values,spec,0});s.Write(writer);observations.Add(values);names.Add(s.GetName());}
        var p=transform.localPosition;var v=body.linearVelocity;
        var row=new {decision=decisionIndex++,step=agent.StepCount,t=agent.DiagnosticEpisodeSeconds,phase=recovering?"teacher_recovery":"policy",position=new[]{p.x,p.y,p.z},velocity=new[]{v.x,v.y,v.z},sensorNames=names,observations=observations,action=new[]{actions.ContinuousActions[0],actions.ContinuousActions[1]},contacts=contacts.ToArray(),contactAge=Time.fixedTime-contactTime};
        DecisionRows++;
        if(recovering)recovery.Add(row);else {history.Enqueue(row);while(history.Count>120)history.Dequeue();}
        if(!recovering&&!pendingRecovery&&RecoverLocalStall){
            bool local=Vector2.Distance(new Vector2(p.x,p.z),StallCenter)<=StallRadius&&new Vector2(v.x,v.z).magnitude<StallSpeed;
            if(!local)stallStarted=-1;else if(stallStarted<0)stallStarted=agent.DiagnosticEpisodeSeconds;
            else if(agent.DiagnosticEpisodeSeconds-stallStarted>=StallDuration)TerminalRecorded("LocalStall");
        }
    }
    void OnCollisionEnter(Collision collision){RecordContacts(collision);}
    void OnCollisionStay(Collision collision){RecordContacts(collision);}
    void RecordContacts(Collision collision){if(contactTime!=Time.fixedTime)contacts.Clear();contactTime=Time.fixedTime;foreach(var c in collision.contacts)contacts.Add(new{tag=collision.collider.tag,name=collision.collider.name,normal=new[]{c.normal.x,c.normal.y,c.normal.z}});}
    public void TerminalRecorded(string outcome)
    {
        if(Finished)return;
        if(!recovering){PolicyOutcome=outcome;failurePosition=transform.localPosition;
            if(outcome!="Goal")Write("policy",new{outcome=outcome,spawn=agent.CurrentSpawnIndex+1,seed=Seed,trial=Trial,model=initialModel,modelSha256=ModelHash,seconds=outcome=="LocalStall"?agent.DiagnosticEpisodeSeconds:agent.LastEpisodeSeconds,terminalPosition=new[]{failurePosition.x,failurePosition.y,failurePosition.z},stallCenter=new[]{StallCenter.x,StallCenter.y},stallSpeed=StallSpeed,stallDuration=StallDuration,rows=history.ToArray()});
            pendingRecovery=(RecoverTimeout&&outcome=="Timeout")||(RecoverLocalStall&&outcome=="LocalStall");pendingFinish=!pendingRecovery;
        }else{RecoveryOutcome=outcome;pendingFinish=true;}
    }
    string Key(){return RunLabel+"-S"+(agent.CurrentSpawnIndex+1).ToString("00")+"-T"+Trial.ToString("00");}
    void Write(string phase,object payload){System.IO.Directory.CreateDirectory("Diagnostics/DataPreparation/Traces");System.IO.File.WriteAllText("Diagnostics/DataPreparation/Traces/"+Key()+"-"+phase+".json",Newtonsoft.Json.JsonConvert.SerializeObject(payload));}
    void FixedUpdate()
    {
        if(agent==null||Finished)return;
        if(pendingRecovery){pendingRecovery=false;recovering=true;observed=false;
            GetComponent<BehaviorParameters>().BehaviorType=BehaviorType.HeuristicOnly;
            var teacher=gameObject.AddComponent<MazeDemonstrationTeacher>();teacher.Speed=.6f;teacher.BeginRecovery(body.position);
            agent.BeginDiagnosticRecovery();
            DemoName="R"+Seed+"S"+(agent.CurrentSpawnIndex+1).ToString("00")+"T"+Trial.ToString("00");
            recorder=gameObject.AddComponent<DemonstrationRecorder>();recorder.DemonstrationName=DemoName;recorder.DemonstrationDirectory="Demonstrations/VerifiedRecovery";recorder.Record=true;
            typeof(DemonstrationRecorder).GetMethod("LazyInitialize",BindingFlags.NonPublic|BindingFlags.Instance).Invoke(recorder,new object[]{null});
            var p=transform.localPosition;Write("handoff",new{spawn=agent.CurrentSpawnIndex+1,seed=Seed,trial=Trial,demo=DemoName,policyOutcome=PolicyOutcome,failurePosition=new[]{failurePosition.x,failurePosition.y,failurePosition.z},handoffPosition=new[]{p.x,p.y,p.z},teleported=false});
        }
        if(pendingFinish){pendingFinish=false;
            if(recovering){Write("recovery",new{outcome=RecoveryOutcome,spawn=agent.CurrentSpawnIndex+1,seed=Seed,trial=Trial,demo=DemoName,model=initialModel,seconds=agent.LastEpisodeSeconds,rows=recovery});agent.EndEpisode();recorder.Record=false;recorder.Close();}
            Finished=true;transform.parent.gameObject.SetActive(false);
        }
    }
}
