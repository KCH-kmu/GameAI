using UnityEngine;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Demonstrations;
// Recording-only component; no runtime policy correction in training/evaluation.
[DefaultExecutionOrder(200)]
public class MazeLateCornerCapture : MonoBehaviour
{
    public int Variant;
    FP_0000000_Agent agent; MazeDemonstrationTeacher teacher; DemonstrationRecorder recorder;
    Vector3 anchor; float dwell,elapsed,terminalAt=-1; bool handed;
    void Start()
    {
        agent=GetComponent<FP_0000000_Agent>();teacher=GetComponent<MazeDemonstrationTeacher>();recorder=GetComponent<DemonstrationRecorder>();
        foreach(var b in UnityEngine.Object.FindObjectsByType<BehaviorParameters>(FindObjectsSortMode.None))
            if(b.BehaviorType==BehaviorType.InferenceOnly && b.DeterministicInference)
                throw new System.InvalidOperationException("Late-corner recording must use stochastic inference only.");
        anchor=transform.position;Time.timeScale=5;
    }
    void FixedUpdate()
    {
        elapsed+=Time.fixedDeltaTime;
        var d=transform.position-anchor;d.y=0;
        if(d.magnitude>.3f){anchor=transform.position;dwell=0;}else dwell+=Time.fixedDeltaTime;
        var p=transform.localPosition;
        bool region=p.x>-7.2f&&p.x<-5.8f&&p.z>-6.4f&&p.z<-4.7f;
        if(!handed&&region&&dwell>.4f+(Variant%6)*.12f)
        {
            var action=agent.GetStoredActionBuffers().ContinuousActions;
            var ax=action[0];var az=action[1];var vel=GetComponent<Rigidbody>().linearVelocity;
            GetComponent<BehaviorParameters>().BehaviorType=BehaviorType.HeuristicOnly;
            teacher.enabled=true;teacher.BeginRecovery(transform.position);recorder.Record=true;handed=true;
            var expert=teacher.GetAction();
            System.IO.Directory.CreateDirectory("Diagnostics/LateHandoffs");
            System.IO.File.WriteAllText("Diagnostics/LateHandoffs/"+recorder.DemonstrationName+".json",Newtonsoft.Json.JsonConvert.SerializeObject(new{spawn=agent.ForcedSpawnIndex+1,x=p.x,z=p.z,vx=vel.x,vz=vel.z,actionX=ax,actionZ=az,expertX=expert.x,expertZ=expert.y,dwell=dwell}));
        }
        if(agent.GoalsReached+agent.Falls>0&&terminalAt<0)terminalAt=Time.fixedTime;
        if((terminalAt>=0&&Time.fixedTime-terminalAt>.24f)||elapsed>210)
        {
            recorder.Record=false;recorder.Close();
            System.IO.Directory.CreateDirectory("Diagnostics/LateOutcomes");
            System.IO.File.WriteAllText("Diagnostics/LateOutcomes/"+recorder.DemonstrationName+".json",Newtonsoft.Json.JsonConvert.SerializeObject(new{spawn=agent.ForcedSpawnIndex+1,handed=handed,outcome=agent.LastOutcome}));
            transform.parent.gameObject.SetActive(false);
        }
    }
}
