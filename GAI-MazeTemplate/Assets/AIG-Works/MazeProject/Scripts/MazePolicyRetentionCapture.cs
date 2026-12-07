using UnityEngine;
using Unity.MLAgents.Demonstrations;
// Record one unmodified policy episode, including its terminal message.
[DefaultExecutionOrder(200)]
public class MazePolicyRetentionCapture : MonoBehaviour
{
    FP_0000000_Agent agent;DemonstrationRecorder recorder;float elapsed,terminalAt=-1;
    void Start(){agent=GetComponent<FP_0000000_Agent>();recorder=GetComponent<DemonstrationRecorder>();Time.timeScale=5;}
    void FixedUpdate()
    {
        elapsed+=Time.fixedDeltaTime;
        if(agent.GoalsReached+agent.Falls>0&&terminalAt<0)terminalAt=Time.fixedTime;
        if((terminalAt>=0&&Time.fixedTime-terminalAt>.24f)||elapsed>210)
        {
            recorder.Record=false;recorder.Close();
            System.IO.Directory.CreateDirectory("Diagnostics/LateRetentionOutcomes");
            System.IO.File.WriteAllText("Diagnostics/LateRetentionOutcomes/"+recorder.DemonstrationName+".json",Newtonsoft.Json.JsonConvert.SerializeObject(new{spawn=agent.ForcedSpawnIndex+1,outcome=agent.LastOutcome}));
            transform.parent.gameObject.SetActive(false);
        }
    }
}
