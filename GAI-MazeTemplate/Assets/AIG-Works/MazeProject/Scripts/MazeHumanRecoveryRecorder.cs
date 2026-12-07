using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Reflection;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Newtonsoft.Json.Linq;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

// Isolated human demonstrations only. The yellow checkpoint is NOT a policy input.
// It terminates a recovery segment, never pretends to be the original maze goal.
public class MazeHumanRecoveryRecorder:MonoBehaviour
{
    public TextAsset Scenarios;
    public Transform Checkpoint;
    public string OutputRoot="Demonstrations/HumanRecoverySegments";
    public bool SyntheticInput;
    public Vector2 SyntheticAction;
    public bool Recording {get;private set;}
    public string Status {get;private set;}="Preparing";
    public string LastSaved {get;private set;}="";
    public int SelectedIndex {get;private set;}=-1;
    public int Frames {get;private set;}
    FP_0000000_Agent agent;Rigidbody body;JArray cases;StreamWriter writer;
    MethodInfo setTarget;bool observed,arming,completed;float readyAt,started,oldScale,oldFixed;
    string take,folder;int savedSuccess;List<int> bag=new List<int>();System.Random random=new System.Random();
    List<object> contacts=new List<object>();float contactTime;Camera cameraView;
    JObject Current {get{return (JObject)cases[SelectedIndex];}}
    Vector3 V(JToken t){return new Vector3((float)t[0],(float)t[1],(float)t[2]);}
    void Awake(){oldScale=Time.timeScale;oldFixed=Time.fixedDeltaTime;Time.timeScale=1;Time.fixedDeltaTime=.02f;}
    void Start(){
        agent=GetComponent<FP_0000000_Agent>();body=GetComponent<Rigidbody>();
        if(UnityEngine.SceneManagement.SceneManager.GetActiveScene().name!="MazeHumanRecoveryRecording" || GetComponent<BehaviorParameters>().BehaviorType!=BehaviorType.HeuristicOnly || GetComponent<MazeDemonstrationTeacher>()!=null)throw new InvalidOperationException("Recovery recorder requires its isolated human-only scene");
        agent.HoldTerminalForDiagnostics=true;cases=JArray.Parse(Scenarios.text);if(cases.Count==0)throw new InvalidOperationException("No recovery scenarios");
        setTarget=typeof(ObservationWriter).GetMethods(BindingFlags.NonPublic|BindingFlags.Instance).First(m=>m.Name=="SetTarget"&&m.GetParameters().Length==3&&m.GetParameters()[1].ParameterType==typeof(ObservationSpec));
        cameraView=Camera.main;NextCase();
    }
    public void NextCase(){
        if(Recording)Stop("Skipped");arming=false;
        if(bag.Count==0){bag=Enumerable.Range(0,cases.Count).OrderBy(_=>random.Next()).ToList();}
        SelectedIndex=bag[0];bag.RemoveAt(0);Prepare();
    }
    void Prepare(){
        completed=false;Frames=0;observed=false;agent.ForcedSpawnIndex=(int)Current["spawn"]-1;agent.EndEpisode();
        readyAt=float.PositiveInfinity;if(placement!=null)StopCoroutine(placement);placement=StartCoroutine(PlaceAfterReset());
        Checkpoint.localPosition=V(Current["checkpoint"]);Status="Ready: F5 to record. Reach the yellow marker.";
        var start=transform.parent.TransformPoint(V(Current["start"]));
        if(cameraView!=null){Vector3 middle=(start+Checkpoint.position)*.5f;cameraView.transform.position=new Vector3(middle.x,70,middle.z);cameraView.transform.rotation=Quaternion.Euler(90,0,0);cameraView.orthographic=true;cameraView.orthographicSize=Mathf.Max(9,Vector3.Distance(start,Checkpoint.position)*.8f+3);}
        savedSuccess=0;string dir=Path.Combine(OutputRoot,"training");if(Directory.Exists(dir))foreach(string f in Directory.GetFiles(dir,"*.summary.json"))try{var s=JObject.Parse(File.ReadAllText(f));if((string)s["case_id"]==(string)Current["id"]&&(bool?)s["recovery_success"]==true)savedSuccess++;}catch(Exception){}
    }
    System.Collections.IEnumerator PlaceAfterReset(){
        // Academy applies its queued episode reset on a physics step; place only afterwards.
        yield return new WaitForFixedUpdate();yield return new WaitForFixedUpdate();
        body.position=transform.parent.TransformPoint(V(Current["start"]));transform.position=body.position;body.linearVelocity=Vector3.zero;body.angularVelocity=Vector3.zero;body.WakeUp();
        GetComponent<MazeExplorationMemory>().ResetMemory();contacts.Clear();Physics.SyncTransforms();readyAt=Time.time+1.6f;
    }
    Coroutine placement;
    public System.Collections.IEnumerator SmokeValidateStarts(){
        if(!SyntheticInput||Recording)throw new InvalidOperationException("Smoke-only idle check");
        var results=new JArray();
        for(int i=0;i<cases.Count;i++){
            SelectedIndex=i;Prepare();yield return new WaitForSeconds(.25f);
            var expected=transform.parent.TransformPoint(V(Current["start"]));float error=Vector3.Distance(body.position,expected);
            results.Add(new JObject{{"case_id",Current["id"]},{"position_error",error},{"passed",error<.15f}});
        }
        Directory.CreateDirectory("Diagnostics/HumanRecoverySetup");File.WriteAllText("Diagnostics/HumanRecoverySetup/start-smoke.json",results.ToString());NextCase();
    }
    public void Begin(){if(Recording||arming||cases==null)return;if(completed)NextCase();arming=true;Status="Preparing sensors...";}
    void StartWriting(){
        arming=false;folder=Path.Combine(OutputRoot,SyntheticInput?"smoke-tests":"training");Directory.CreateDirectory(folder);
        take=DateTime.UtcNow.ToString("yyyyMMddTHHmmssfffZ")+"_"+(string)Current["id"]+"_"+Guid.NewGuid().ToString("N").Substring(0,8);
        writer=new StreamWriter(new FileStream(Path.Combine(folder,take+".frames.jsonl"),FileMode.CreateNew,FileAccess.Write,FileShare.Read),new System.Text.UTF8Encoding(false)){AutoFlush=true};
        Frames=0;started=agent.DiagnosticEpisodeSeconds;Recording=true;observed=false;
        var originalGoal=transform.parent.Find("Goal").localPosition;
        Write(new{type="header",schema="maze-human-recovery-segment-v1",case_id=(string)Current["id"],source=SyntheticInput?"synthetic_smoke_test":"human_keyboard",partition="training",scenario=Current,observation_shapes=new[]{250,242},goal_observation="original_maze_goal_unchanged",checkpoint_is_policy_input=false,reset_mode="recorded_failure_position_zero_velocity_history_warmup",exact_failure_replay=false,normal_speed=.6f,precision_speed=.3f,decision_period=GetComponent<DecisionRequester>().DecisionPeriod,fixed_delta_time=Time.fixedDeltaTime,noise=0,original_goal_local=new[]{originalGoal.x,originalGoal.y,originalGoal.z},alignment="observation[t], actual_action[t]",auto_training=false});
        Status="RECORDING: reach the yellow marker.";
    }
    public Vector2 GetAction(){
        if(!Recording)return Vector2.zero;if(SyntheticInput)return Vector2.ClampMagnitude(SyntheticAction,1);
        Vector2 a=Vector2.zero;bool slow=false;
#if ENABLE_INPUT_SYSTEM
        var k=Keyboard.current;if(k!=null){a.x=(k.dKey.isPressed||k.rightArrowKey.isPressed?1:0)-(k.aKey.isPressed||k.leftArrowKey.isPressed?1:0);a.y=(k.wKey.isPressed||k.upArrowKey.isPressed?1:0)-(k.sKey.isPressed||k.downArrowKey.isPressed?1:0);slow=k.leftShiftKey.isPressed||k.rightShiftKey.isPressed;}
#elif ENABLE_LEGACY_INPUT_MANAGER
        a=new Vector2(Input.GetAxisRaw("Horizontal"),Input.GetAxisRaw("Vertical"));slow=Input.GetKey(KeyCode.LeftShift)||Input.GetKey(KeyCode.RightShift);
#endif
        return Vector2.ClampMagnitude(a,1)*(slow?.3f:.6f);
    }
    public void Observed(){if(Recording)observed=true;}
    public void Record(ActionBuffers actions){
        if(!Recording||!observed)return;observed=false;
        var sensors=(List<ISensor>)typeof(Agent).GetField("sensors",BindingFlags.NonPublic|BindingFlags.Instance).GetValue(agent);var obs=new List<float[]>();
        foreach(var s in sensors){var spec=s.GetObservationSpec();int n=1;for(int i=0;i<spec.Shape.Length;i++)n*=spec.Shape[i];var values=new float[n];var w=new ObservationWriter();setTarget.Invoke(w,new object[]{values,spec,0});s.Write(w);obs.Add(values);}
        if(obs.Count!=2||obs[0].Length!=250||obs[1].Length!=242){Stop("InvalidObservation");return;}
        var pos=transform.localPosition;var v=body.linearVelocity;var a=Vector2.ClampMagnitude(new Vector2(actions.ContinuousActions[0],actions.ContinuousActions[1]),1);
        Write(new{type="step",index=Frames,t=agent.DiagnosticEpisodeSeconds-started,position=new[]{pos.x,pos.y,pos.z},velocity=new[]{v.x,v.y,v.z},observations=obs,action=new[]{a.x,a.y},applied_movement=new[]{a.x,a.y},contacts=contacts.ToArray(),contact_age=Time.fixedTime-contactTime});Frames++;
    }
    void Write(object row){writer.WriteLine(Newtonsoft.Json.JsonConvert.SerializeObject(row));}
    public void Terminal(string outcome){if(Recording)Stop(outcome);}
    public void Stop(string outcome="Interrupted"){
        arming=false;if(!Recording)return;Recording=false;observed=false;body.linearVelocity=Vector3.zero;
        bool success=outcome=="RecoveryCheckpoint";var summary=new{schema="maze-human-recovery-segment-v1",take_id=take,case_id=(string)Current["id"],spawn=(int)Current["spawn"],source=SyntheticInput?"synthetic_smoke_test":"human_keyboard",partition="training",outcome,recovery_success=success,global_goal_success=outcome=="Goal",training_eligible=!SyntheticInput&&success&&Frames>0,requires_recovery_segment_loader=true,value_terminal_for_original_task=false,frames=Frames,seconds=agent.DiagnosticEpisodeSeconds-started,frames_file=take+".frames.jsonl",auto_training=false};
        Write(new{type="terminal",summary});writer.Dispose();writer=null;LastSaved=Path.Combine(folder,take+".summary.json");File.WriteAllText(LastSaved,Newtonsoft.Json.JsonConvert.SerializeObject(summary,Newtonsoft.Json.Formatting.Indented));
        completed=true;if(success&&!SyntheticInput)savedSuccess++;Status=success?"ESCAPE SAVED! F5 = next random case.":"Saved: "+outcome+". R = retry; F5 = next.";
    }
    public void Restart(){Stop("Restarted");arming=false;Prepare();Begin();}
    void Update(){
        if(arming&&Time.time>=readyAt)StartWriting();
        if(Recording){var d=body.position-Checkpoint.position;if(new Vector2(d.x,d.z).magnitude<=.65f&&Mathf.Abs(d.y)<2&&Frames>0)Stop("RecoveryCheckpoint");}
#if ENABLE_INPUT_SYSTEM
        var k=Keyboard.current;if(k!=null){if(k.f5Key.wasPressedThisFrame)Begin();if(k.rKey.wasPressedThisFrame)Restart();if(k.nKey.wasPressedThisFrame)NextCase();if(k.escapeKey.wasPressedThisFrame)Stop("Interrupted");}
#endif
        if(cameraView!=null){float w=Mathf.Min(310,Screen.width*.35f);cameraView.rect=new Rect(w/Screen.width,0,1-w/Screen.width,1);}
    }
    void OnGUI(){
        float w=Mathf.Min(310,Screen.width*.35f);GUILayout.BeginArea(new Rect(8,8,w-16,Screen.height-16),GUI.skin.box);
        GUILayout.Label("RECOVERY DEMO RECORDER");GUILayout.Label("WASD / Arrows: move\nShift: slow / precise\nYellow marker = escape finish\nF5: record / next after success\nR: retry same case\nN: another random case\nEsc: save incomplete / stop");
        if(cases!=null&&SelectedIndex>=0){GUILayout.Space(8);GUILayout.Label("Case "+(SelectedIndex+1)+" / "+cases.Count+" | Start "+Current["spawn"]);GUILayout.Label((string)Current["id"]);GUILayout.Label("Saved escapes here: "+savedSuccess+"\nAim for 2-3 varied successes per case.");}
        GUI.enabled=!Recording&&!arming;if(GUILayout.Button("Record / next [F5]",GUILayout.Height(34)))Begin();GUI.enabled=true;
        if(GUILayout.Button("Retry same case [R]"))Restart();if(GUILayout.Button("New random case [N]"))NextCase();if(GUILayout.Button("Stop and save [Esc]"))Stop();
        GUILayout.Space(8);GUILayout.Label(Status);GUILayout.Label("Frames: "+Frames+"\nTRAIN only; no automatic learning.\nOriginal maze goal is unchanged.\nThis saves a short recovery segment.");
        if(LastSaved!="")GUILayout.Label("Saved:\n"+Path.GetFileName(LastSaved));GUILayout.EndArea();
    }
    void OnCollisionEnter(Collision c){Contact(c);}void OnCollisionStay(Collision c){Contact(c);}
    void Contact(Collision c){if(contactTime!=Time.fixedTime)contacts.Clear();contactTime=Time.fixedTime;foreach(var x in c.contacts)contacts.Add(new{name=c.collider.name,normal=new[]{x.normal.x,x.normal.y,x.normal.z}});}
    void OnDisable(){if(Recording)Stop("RecordingStopped");if(writer!=null)writer.Dispose();Time.timeScale=oldScale;Time.fixedDeltaTime=oldFixed;}
}
