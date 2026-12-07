using UnityEngine;
using Unity.MLAgents;
using System.Linq;
[DefaultExecutionOrder(-20000)]
public class MazePreparationSession : MonoBehaviour
{
    public int Seed=101;public string RunLabel="prep101";
    MazeFailureCapture[] captures;
    void Awake(){Academy.Instance.InferenceSeed=Seed;UnityEngine.Random.InitState(Seed);Time.timeScale=25;}
    void Start(){captures=UnityEngine.Object.FindObjectsByType<MazeFailureCapture>(FindObjectsSortMode.InstanceID);}
    void Update(){if(captures==null||captures.Any(c=>!c.Finished))return;
        System.IO.File.WriteAllText("Diagnostics/DataPreparation/"+RunLabel+"-summary.json",Newtonsoft.Json.JsonConvert.SerializeObject(captures.Select(c=>new{spawn=c.GetComponent<FP_0000000_Agent>().ForcedSpawnIndex+1,trial=c.Trial,policy=c.PolicyOutcome,recovery=c.RecoveryOutcome,demo=c.DemoName,rows=c.DecisionRows})));
        Time.timeScale=1;
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying=false;
#endif
    }
}
