using UnityEngine;
using Unity.MLAgents.Sensors;
using System.Collections.Generic;

// Internal recovery mode only. No route, spawn index, goal direction or forced movement.
// Candidate models consume this scalar after the unchanged242 vector observations.
public class MazeRecoveryLifecycle:MonoBehaviour
{
    public bool UseProgressWindow=false;
    public string TriggerReason {get;private set;}="None";
    public string ReleaseReason {get;private set;}="None";
    struct Sample {public float time;public Vector3 position;}
    readonly List<Sample> window=new List<Sample>();
    public float Gain {get;private set;}
    public string Phase {get;private set;}="Normal";
    public int Activations {get;private set;}
    public int Releases {get;private set;}
    FP_0000000_Agent agent;Rigidbody body;
    Vector3 previous,entry;Vector2 lastAction;float lastTime,slowFor,progressFor,phaseTime,wallTime=-100;
    bool initialized;
    void Awake(){agent=GetComponent<FP_0000000_Agent>();body=GetComponent<Rigidbody>();}
    public void ResetMode(){initialized=false;Gain=0;Phase="Normal";Activations=0;Releases=0;slowFor=0;progressFor=0;phaseTime=0;lastAction=Vector2.zero;wallTime=-100;window.Clear();TriggerReason="None";ReleaseReason="None";}
    public void Applied(Vector2 action){lastAction=action;}
    public void Observe(VectorSensor sensor){
        float t=agent.DiagnosticEpisodeSeconds;var p=body.position;
        if(!initialized||t<lastTime){previous=p;lastTime=t;initialized=true;sensor.AddObservation(Gain);return;}
        float dt=t-lastTime;if(dt<=.00001f){sensor.AddObservation(Gain);return;}
        float speed=new Vector2(p.x-previous.x,p.z-previous.z).magnitude/dt;
        bool pushing=lastAction.magnitude>.1f;bool wall=t-wallTime<.2f;
        window.Add(new Sample{time=t,position=p});
        while(window.Count>1&&t-window[0].time>3.1f)window.RemoveAt(0);
        float travelled=0;for(int i=1;i<window.Count;i++)travelled+=Vector3.Distance(window[i-1].position,window[i].position);
        bool looping=UseProgressWindow&&window.Count>1&&t-window[0].time>=3f&&travelled>=2f&&Vector3.Distance(p,window[0].position)<.8f;
        phaseTime+=dt;
        if(Phase=="Normal"){
            slowFor=pushing&&speed<(wall?.6f:.35f)?slowFor+dt:0;
            if(slowFor>=(wall?.6f:.8f)||looping){TriggerReason=looping?"Loop":"Stall";ReleaseReason="None";Phase="Recovering";Gain=1;entry=p;phaseTime=0;progressFor=0;Activations++;}
        }else if(Phase=="Recovering"){
            bool escaped=new Vector2(p.x-entry.x,p.z-entry.z).magnitude>=(UseProgressWindow?2f:1.2f)&&speed>=1.2f&&(!UseProgressWindow||(!looping&&t-wallTime>=.4f));
            progressFor=escaped?progressFor+dt:0;
            bool recovered=progressFor>=(UseProgressWindow?.6f:.3f);
            if(recovered||phaseTime>=(UseProgressWindow?8f:4f)){ReleaseReason=recovered?"Escape":"SafetyTimeout";Phase="Fading";phaseTime=0;Releases++;}
        }else if(Phase=="Fading"){
            Gain=Mathf.Clamp01(1-phaseTime/.3f);
            if(phaseTime>=.3f){Gain=0;Phase="Cooldown";phaseTime=0;slowFor=0;window.Clear();}
        }else if(Phase=="Cooldown"&&phaseTime>=.5f){Phase="Normal";phaseTime=0;slowFor=0;}
        previous=p;lastTime=t;sensor.AddObservation(Gain);
    }
    void OnCollisionEnter(Collision c){Contact(c);}void OnCollisionStay(Collision c){Contact(c);}
    void Contact(Collision c){if(c.collider.CompareTag("wall")&&agent!=null)wallTime=agent.DiagnosticEpisodeSeconds;}
}
