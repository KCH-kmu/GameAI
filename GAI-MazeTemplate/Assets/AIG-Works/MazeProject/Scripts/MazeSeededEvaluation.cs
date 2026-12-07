using UnityEngine;
using Unity.MLAgents;
using System.Collections.Generic;
// Evaluation-only observer. Does not alter rewards, positions, or policy actions.
[DefaultExecutionOrder(-20000)]
public class MazeSeededEvaluation : MonoBehaviour
{
    public int Seed=101;
    public string OutputName="robust-baseline-s101";
    public bool Deterministic;
    public bool CaptureDiagnostics;
    public float EvaluationTimeScale=5f;
    Queue<object>[] traces;
    float nextTrace;
    float[] nextAgentTrace;
    FP_0000000_Agent[] agents;
    bool[] done;
    List<object> rows=new List<object>();
    float elapsed;
    void Awake(){Academy.Instance.InferenceSeed=Seed;UnityEngine.Random.InitState(Seed);Time.timeScale=EvaluationTimeScale;}
    void Start(){agents=UnityEngine.Object.FindObjectsByType<FP_0000000_Agent>(FindObjectsSortMode.InstanceID);done=new bool[agents.Length];traces=new Queue<object>[agents.Length];nextAgentTrace=new float[agents.Length];for(int i=0;i<agents.Length;i++)traces[i]=new Queue<object>();}
    void FixedUpdate()
    {
        if(!CaptureDiagnostics||agents==null)return;
        for(int i=0;i<agents.Length;i++){
            var a=agents[i];if(done[i]||a.GoalsReached+a.Falls+a.ObstacleHits+a.Timeouts>0||a.DiagnosticEpisodeSeconds<nextAgentTrace[i])continue;
            nextAgentTrace[i]=a.DiagnosticEpisodeSeconds+.2f;
            var p=a.transform.localPosition;var v=a.GetComponent<Rigidbody>().linearVelocity;var act=a.GetStoredActionBuffers().ContinuousActions;
            traces[i].Enqueue(new{t=a.DiagnosticEpisodeSeconds,x=p.x,z=p.z,vx=v.x,vz=v.z,ax=act.Length>0?act[0]:0f,az=act.Length>1?act[1]:0f});
            if(traces[i].Count>1000)traces[i].Dequeue();
        }
    }
    void Update()
    {
        if(agents==null)return;
        elapsed+=Time.deltaTime;
        for(int i=0;i<agents.Length;i++)
        {
            if(done[i])continue;var a=agents[i];
            bool terminal=a.GoalsReached+a.Falls+a.ObstacleHits+a.Timeouts>0;
            if(terminal||elapsed>=180)
            {
                var p=a.transform.localPosition;
                rows.Add(new{environment=a.transform.parent.name,spawn=a.ForcedSpawnIndex+1,outcome=terminal?a.LastOutcome:"NotReachedWithinObservationWindow",seconds=terminal?a.LastEpisodeSeconds:elapsed,timePenalty=terminal?(float?)a.LastEpisodeTimePenalty:null,totalReward=terminal?(float?)a.LastEpisodeTotalReward:null,unfinishedX=terminal?(float?)a.LastEpisodePosition.x:p.x,unfinishedZ=terminal?(float?)a.LastEpisodePosition.z:p.z,tail=CaptureDiagnostics?traces[i].ToArray():null});
                done[i]=true;a.transform.parent.gameObject.SetActive(false);
            }
        }
        if(rows.Count==agents.Length)
        {
            System.IO.File.WriteAllText("Diagnostics/"+OutputName+".json",Newtonsoft.Json.JsonConvert.SerializeObject(new{seed=Seed,deterministic=Deterministic,windowSeconds=180,timeScale=EvaluationTimeScale,fixedDeltaTime=Time.fixedDeltaTime,rows=rows},Newtonsoft.Json.Formatting.Indented));
            enabled=false;Time.timeScale=1;
#if UNITY_EDITOR
            UnityEditor.EditorApplication.isPlaying=false;
#endif
        }
    }
}

