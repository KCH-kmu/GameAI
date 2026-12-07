using UnityEngine;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Demonstrations;

// Attached exclusively to the temporary demonstration scene.
[DefaultExecutionOrder(200)]
public class MazeFloorDemoCapture : MonoBehaviour
{
    FP_0000000_Agent agent;
    MazeDemonstrationTeacher teacher;
    DemonstrationRecorder recorder;
    bool handed;
    float terminalAt=-1f;
    float elapsed;
    void Start()
    {
        agent=GetComponent<FP_0000000_Agent>();
        teacher=GetComponent<MazeDemonstrationTeacher>();
        recorder=GetComponent<DemonstrationRecorder>();
        if(agent.ForcedSpawnIndex!=7 || teacher.enabled)
            throw new System.InvalidOperationException("Floor capture requires baseline-policy spawn 8.");
        Time.timeScale=5;
    }
    void FixedUpdate()
    {
        elapsed+=Time.fixedDeltaTime;
        if(!handed && transform.localPosition.x>=28.55f+(teacher.TrialVariant%8)*0.07f)
        {
            GetComponent<BehaviorParameters>().BehaviorType=BehaviorType.HeuristicOnly;
            teacher.enabled=true;
            teacher.BeginRecovery(transform.position);
            recorder.Record=true;
            handed=true;
        }
        if(agent.GoalsReached+agent.Falls>0 && terminalAt<0)terminalAt=Time.fixedTime;
        // Allow ML-Agents to write terminal info and begin the next episode.
        if((terminalAt>=0 && Time.fixedTime-terminalAt>.24f)||elapsed>210)
        {
            recorder.Record=false;
            recorder.Close();
            transform.parent.gameObject.SetActive(false);
        }
    }
}
