using UnityEngine;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Demonstrations;
// Recording scene only. Handoff from the actual candidate policy, without teleporting.
[DefaultExecutionOrder(200)]
public class MazeJunctionDemoCapture : MonoBehaviour
{
    public int Variant;
    FP_0000000_Agent agent;
    MazeDemonstrationTeacher teacher;
    DemonstrationRecorder recorder;
    Vector3 anchor;
    float dwell,elapsed,terminalAt=-1;
    bool handed;
    void Start()
    {
        agent=GetComponent<FP_0000000_Agent>();teacher=GetComponent<MazeDemonstrationTeacher>();recorder=GetComponent<DemonstrationRecorder>();
        var own=GetComponent<BehaviorParameters>();
        // Academy caches ModelRunner by model/device, not deterministicInference.
        // Record the two modes in separate Play sessions instead of silently mixing them.
        foreach(var other in UnityEngine.Object.FindObjectsByType<BehaviorParameters>(FindObjectsSortMode.None))
            if(other.BehaviorType==BehaviorType.InferenceOnly && other.DeterministicInference!=own.DeterministicInference)
                throw new System.InvalidOperationException("Record deterministic and stochastic policies in separate Play sessions.");
        anchor=transform.position;Time.timeScale=5;
    }
    void FixedUpdate()
    {
        elapsed+=Time.fixedDeltaTime;
        Vector3 delta=transform.position-anchor;delta.y=0;
        if(delta.magnitude>.65f){anchor=transform.position;dwell=0;}else dwell+=Time.fixedDeltaTime;
        bool repair8=agent.ForcedSpawnIndex==7 && elapsed>7f+Variant*.31f;
        bool stuck=agent.ForcedSpawnIndex!=7 && elapsed>6f && dwell>1.2f+(Variant%4)*.2f;
        if(!handed && (repair8||stuck))
        {
            var act=agent.GetStoredActionBuffers().ContinuousActions;
            var before=new Vector2(act[0],act[1]);
            GetComponent<BehaviorParameters>().BehaviorType=BehaviorType.HeuristicOnly;
            teacher.enabled=true;teacher.BeginRecovery(transform.position);recorder.Record=true;handed=true;
            var p=transform.localPosition;var v=GetComponent<Rigidbody>().linearVelocity;var expert=teacher.GetAction();
            var row=new{spawn=agent.ForcedSpawnIndex+1,variant=Variant,x=p.x,z=p.z,vx=v.x,vz=v.z,policyX=before.x,policyZ=before.y,expertX=expert.x,expertZ=expert.y};
            System.IO.Directory.CreateDirectory("Diagnostics/JunctionHandoffs");
            System.IO.File.WriteAllText("Diagnostics/JunctionHandoffs/"+recorder.DemonstrationName+".json",Newtonsoft.Json.JsonConvert.SerializeObject(row));
        }
        if(agent.GoalsReached+agent.Falls>0&&terminalAt<0)terminalAt=Time.fixedTime;
        if((terminalAt>=0&&Time.fixedTime-terminalAt>.24f)||elapsed>210)
        {
            recorder.Record=false;recorder.Close();
            System.IO.Directory.CreateDirectory("Diagnostics/JunctionOutcomes");
            System.IO.File.WriteAllText("Diagnostics/JunctionOutcomes/"+recorder.DemonstrationName+".json",Newtonsoft.Json.JsonConvert.SerializeObject(new{spawn=agent.ForcedSpawnIndex+1,handed=handed,outcome=agent.LastOutcome}));
            transform.parent.gameObject.SetActive(false);
        }
    }
}
