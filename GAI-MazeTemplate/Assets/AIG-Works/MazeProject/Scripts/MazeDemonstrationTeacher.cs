using UnityEngine;
using System.Collections.Generic;
// Recording-only teacher. Never attached to training or model evaluation agents.
[DefaultExecutionOrder(100)]
public class MazeDemonstrationTeacher : MonoBehaviour
{
    public float Speed=0.6f; List<Vector3> path; int index;
    public float WallExpansion=1.3f;
    public bool PerturbTrainingMotion;
    public int TrialVariant;
    float elapsed;
    MazeRouteReward recoveryPlanner;
    // Recording-only handoff from an actual policy stall; no respawn/teleport.
    public void BeginRecovery(Vector3 start)
    {
        elapsed=0;index=0;path=null;
        var env=transform.parent;
        recoveryPlanner=new MazeRouteReward(env,env.Find("Maze/Ground").GetComponent<Collider>(),env.Find("Goal"),true,1.3f);
        if(recoveryPlanner.Distance(start)>=0)path=recoveryPlanner.Path(start);
    }
    public void BeginRoute(Vector3 start){elapsed=0;var env=transform.parent;path=null;for(float expansion=WallExpansion;expansion>=1.29f;expansion-=0.1f){try{path=new MazeRouteReward(env,env.Find("Maze/Ground").GetComponent<Collider>(),env.Find("Goal"),true,expansion).Path(start);break;}catch(System.InvalidOperationException){}}if(path==null)throw new System.InvalidOperationException("No demonstration path with safe clearance");index=0;}
    // Physical disturbances exist only in HeuristicOnly demonstration scenes.
    // The recorded teacher action is still the corrective action for the observed state.
    void FixedUpdate()
    {
        if(!PerturbTrainingMotion || path==null)return;
        var behavior=GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
        if(behavior.BehaviorType!=Unity.MLAgents.Policies.BehaviorType.HeuristicOnly)
            throw new System.InvalidOperationException("Training disturbances cannot run with a model");
        elapsed+=Time.fixedDeltaTime;
        var body=GetComponent<Rigidbody>();
        float phase=(elapsed+TrialVariant*0.23f)%4f;
        if(phase>2f && phase<2.22f)
            body.linearVelocity=new Vector3(0,body.linearVelocity.y,0);
        else if(phase>3f && phase<3.4f)
        {
            float angle=TrialVariant*Mathf.PI*0.25f;
            body.AddForce(new Vector3(Mathf.Cos(angle),0,Mathf.Sin(angle))*1.5f,ForceMode.VelocityChange);
        }
    }
    public Vector2 GetAction(){var p=transform.position;if(path==null&&recoveryPlanner!=null){if(recoveryPlanner.Distance(p)>=0){path=recoveryPlanner.Path(p);index=0;}else return recoveryPlanner.Guidance(p)*Speed;}if(path==null||index>=path.Count)return Vector2.zero;Vector2 delta=new Vector2(path[index].x-p.x,path[index].z-p.z);while(delta.magnitude<0.03f && index<path.Count-1){index++;delta=new Vector2(path[index].x-p.x,path[index].z-p.z);}return Vector2.ClampMagnitude(delta/0.6f,Speed);}
}
