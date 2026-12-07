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
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

// Human-only capture. A JSONL row is observation[t] plus the actual action[t].
// Never attached to training/inference scenes; no teacher and no path guidance.
public class MazeHumanRecorder:MonoBehaviour
{
    public string OutputRoot="Demonstrations/HumanMemory";
    public int SelectedSpawn=1;
    public int Partition; // 0=test, 1=training, 2=validation
    public bool Recording {get;private set;}
    public string Status="Ready. Select a start, then F5.";
    public string LastSaved {get;private set;}
    public bool SyntheticInput; // smoke-test provenance; never eligible for training
    public Vector2 SyntheticAction;
    FP_0000000_Agent agent;Rigidbody body;StreamWriter writer;
    bool observed;int frames;string takeId,folder,partition,source;
    float started,oldScale,oldFixed;float[][] pendingObservation;
    Vector2 lastAction;
    List<ISensor> sensors;MethodInfo setTarget;
    Camera captureCamera;int trainSuccess,validationSuccess;
    static readonly string[] Partitions={"test","training","validation"};
    void Awake(){oldScale=Time.timeScale;oldFixed=Time.fixedDeltaTime;Time.timeScale=1;Time.fixedDeltaTime=.02f;}
    void Start(){
        agent=GetComponent<FP_0000000_Agent>();body=GetComponent<Rigidbody>();
        if(!UnityEngine.SceneManagement.SceneManager.GetActiveScene().name.StartsWith("MazeHumanRecording")||GetComponent<BehaviorParameters>().BehaviorType!=BehaviorType.HeuristicOnly||GetComponent<MazeDemonstrationTeacher>()!=null)
            throw new InvalidOperationException("Human recording requires isolated manual scene");
        agent.HoldTerminalForDiagnostics=true;
        sensors=(List<ISensor>)typeof(Agent).GetField("sensors",BindingFlags.NonPublic|BindingFlags.Instance).GetValue(agent);
        setTarget=typeof(ObservationWriter).GetMethods(BindingFlags.NonPublic|BindingFlags.Instance).First(m=>m.Name=="SetTarget"&&m.GetParameters().Length==3&&m.GetParameters()[1].ParameterType==typeof(ObservationSpec));
        captureCamera=Camera.main;if(captureCamera==null)captureCamera=UnityEngine.Object.FindFirstObjectByType<Camera>();
        RefreshCounts();
    }
    public Vector2 GetAction(){
        if(!Recording)return Vector2.zero;
        if(SyntheticInput)return Vector2.ClampMagnitude(SyntheticAction,1);
        Vector2 move=Vector2.zero;bool slow=false;
#if ENABLE_INPUT_SYSTEM
        var k=Keyboard.current;if(k!=null){move.x=(k.dKey.isPressed||k.rightArrowKey.isPressed?1:0)-(k.aKey.isPressed||k.leftArrowKey.isPressed?1:0);move.y=(k.wKey.isPressed||k.upArrowKey.isPressed?1:0)-(k.sKey.isPressed||k.downArrowKey.isPressed?1:0);slow=k.leftShiftKey.isPressed||k.rightShiftKey.isPressed;}
#elif ENABLE_LEGACY_INPUT_MANAGER
        move=new Vector2(Input.GetAxisRaw("Horizontal"),Input.GetAxisRaw("Vertical"));slow=Input.GetKey(KeyCode.LeftShift)||Input.GetKey(KeyCode.RightShift);
#endif
        return Vector2.ClampMagnitude(move,1)*(slow?.3f:.6f);
    }
    public void Begin(){
        if(Recording||agent==null)return;
        SelectedSpawn=Mathf.Clamp(SelectedSpawn,1,8);Partition=Mathf.Clamp(Partition,0,2);
        partition=Partitions[Partition];source=SyntheticInput?"synthetic_smoke_test":"human_keyboard";
        agent.ForcedSpawnIndex=SelectedSpawn-1;
        // Mark an idle reset as recorded to avoid counting waiting time as a failure.
        agent.EndEpisode();observed=false;pendingObservation=null;frames=0;lastAction=Vector2.zero;
        takeId=DateTime.UtcNow.ToString("yyyyMMddTHHmmssfffZ")+"_S"+SelectedSpawn+"_"+Guid.NewGuid().ToString("N").Substring(0,8);
        folder=Path.Combine(OutputRoot,source=="human_keyboard"?partition:"smoke-tests");Directory.CreateDirectory(folder);
        try{
            var stream=new FileStream(Path.Combine(folder,takeId+".frames.jsonl"),FileMode.CreateNew,FileAccess.Write,FileShare.Read);
            writer=new StreamWriter(stream,new System.Text.UTF8Encoding(false)){AutoFlush=true};
            Write(new{type="header",schema="maze-human-memory-v1",take_id=takeId,source,partition,spawn=SelectedSpawn,observation_shapes=new[]{250,242},action_size=2,decision_period=GetComponent<DecisionRequester>().DecisionPeriod,fixed_delta_time=Time.fixedDeltaTime,time_scale=Time.timeScale,normal_action_scale=.6f,precision_action_scale=.3f,scene=UnityEngine.SceneManagement.SceneManager.GetActiveScene().path,alignment="observation[t], action[t]",auto_training=false});
            started=agent.DiagnosticEpisodeSeconds;Recording=true;Status="RECORDING - reach the yellow goal. R = restart.";
        }catch(Exception ex){if(writer!=null)writer.Dispose();writer=null;Status="SAVE ERROR: "+ex.Message;}
    }
    public void Observed(){
        if(Recording)observed=true;
    }
    void CaptureObservation(){
        sensors=(List<ISensor>)typeof(Agent).GetField("sensors",BindingFlags.NonPublic|BindingFlags.Instance).GetValue(agent);
        var obs=new List<float[]>();foreach(var s in sensors){var spec=s.GetObservationSpec();int n=1;for(int i=0;i<spec.Shape.Length;i++)n*=spec.Shape[i];var data=new float[n];var w=new ObservationWriter();setTarget.Invoke(w,new object[]{data,spec,0});s.Write(w);obs.Add(data);}
        pendingObservation=obs.ToArray();
    }
    public void Record(ActionBuffers actions){
        if(!Recording||!observed)return;observed=false;
        CaptureObservation();
        if(pendingObservation==null||pendingObservation.Length!=2||pendingObservation[0].Length!=250||pendingObservation[1].Length!=242){Stop("InvalidObservation");return;}
        var p=body.position-transform.parent.position;var v=body.linearVelocity;
        lastAction=Vector2.ClampMagnitude(new Vector2(actions.ContinuousActions[0],actions.ContinuousActions[1]),1);
        Write(new{type="step",index=frames,t=agent.DiagnosticEpisodeSeconds-started,position=new[]{p.x,p.y,p.z},velocity=new[]{v.x,v.y,v.z},observations=pendingObservation,action=new[]{lastAction.x,lastAction.y},highest_stage=agent.HighestStage,stage_reward=agent.StageRewardTotal});frames++;
    }
    public void Terminal(string outcome){if(Recording)Stop(outcome);}
    public void Stop(string outcome="Interrupted"){
        if(!Recording)return;Recording=false;observed=false;
        if(body!=null)body.linearVelocity=Vector3.zero;
        var summary=new{schema="maze-human-memory-v1",take_id=takeId,source,partition,spawn=SelectedSpawn,outcome,success=outcome=="Goal",training_eligible=source=="human_keyboard"&&partition=="training"&&outcome=="Goal"&&frames>0,held_out=partition=="validation",frames,seconds=agent.DiagnosticEpisodeSeconds-started,highest_stage=agent.HighestStage,stage_reward=agent.StageRewardTotal,completed=outcome=="Goal"||outcome=="Fall"||outcome=="Obstacle"||outcome=="Timeout",frames_file=takeId+".frames.jsonl",saved_utc=DateTime.UtcNow.ToString("O")};
        try{Write(new{type="terminal",summary});writer.Dispose();writer=null;
            LastSaved=Path.Combine(folder,takeId+".summary.json");File.WriteAllText(LastSaved,Newtonsoft.Json.JsonConvert.SerializeObject(summary,Newtonsoft.Json.Formatting.Indented),new System.Text.UTF8Encoding(false));
            Status=(outcome=="Goal"?"GOAL SAVED":"SAVED: "+outcome)+" - F5 to try again.";RefreshCounts();
        }catch(Exception ex){Status="SAVE ERROR: "+ex.Message;if(writer!=null)writer.Dispose();writer=null;}
    }
    void Write(object row){writer.WriteLine(Newtonsoft.Json.JsonConvert.SerializeObject(row));}
    public void Restart(){if(Recording)Stop("Restarted");Begin();}
    void RefreshCounts(){trainSuccess=0;validationSuccess=0;if(!Directory.Exists(OutputRoot))return;
        foreach(var f in Directory.GetFiles(OutputRoot,"*.summary.json",SearchOption.AllDirectories))try{var r=Newtonsoft.Json.Linq.JObject.Parse(File.ReadAllText(f));if((string)r["source"]!="human_keyboard"||(int)r["spawn"]!=SelectedSpawn||(string)r["outcome"]!="Goal")continue;if((string)r["partition"]=="training")trainSuccess++;if((string)r["partition"]=="validation")validationSuccess++;}catch(Exception){}
    }
    void Update(){
#if ENABLE_INPUT_SYSTEM
        var k=Keyboard.current;if(k!=null){if(k.f5Key.wasPressedThisFrame)Begin();if(k.rKey.wasPressedThisFrame)Restart();if(k.escapeKey.wasPressedThisFrame)Stop("Interrupted");
            if(!Recording){var keys=new[]{k.digit1Key,k.digit2Key,k.digit3Key,k.digit4Key,k.digit5Key,k.digit6Key,k.digit7Key,k.digit8Key};for(int i=0;i<8;i++)if(keys[i].wasPressedThisFrame){SelectedSpawn=i+1;RefreshCounts();}}}
#endif
        if(captureCamera!=null){float width=Mathf.Min(300,Screen.width*.36f);captureCamera.rect=new Rect(width/Screen.width,0,1-width/Screen.width,1);captureCamera.orthographic=true;captureCamera.orthographicSize=Mathf.Max(34,34/Mathf.Max(.1f,(Screen.width-width)/Screen.height));}
    }
    void OnGUI(){
        float width=Mathf.Min(300,Screen.width*.36f);GUILayout.BeginArea(new Rect(8,8,width-16,Screen.height-16),GUI.skin.box);
        GUILayout.Label("HUMAN MAZE RECORDER");GUILayout.Label("WASD / Arrows: move\nShift: precise movement\nF5: start  |  R: restart  |  Esc: stop");
        GUI.enabled=!Recording;GUILayout.Label("Start point (1-8)");int next=GUILayout.SelectionGrid(SelectedSpawn-1,new[]{"1","2","3","4","5","6","7","8"},4)+1;if(next!=SelectedSpawn){SelectedSpawn=next;RefreshCounts();}
        GUILayout.Label("Recording purpose");Partition=GUILayout.Toolbar(Partition,new[]{"TEST","TRAIN","HOLDOUT"});
        GUILayout.Label("First: record ONE test run.\nLater per start: 2 TRAIN + 1 HOLDOUT.");
        if(GUILayout.Button("Start recording [F5]",GUILayout.Height(32)))Begin();GUI.enabled=true;
        if(GUILayout.Button("Save & restart [R]"))Restart();if(GUILayout.Button("Stop / save incomplete [Esc]"))Stop("Interrupted");
        GUILayout.Space(8);GUILayout.Label(Status);GUILayout.Label("Start "+SelectedSpawn+" | frames "+frames+" | stage "+(agent==null?0:agent.HighestStage));
        GUILayout.Label("Saved goals: TRAIN "+trainSuccess+" / HOLDOUT "+validationSuccess);
        GUILayout.Label("Speed: normal 60%, Shift 30%\nYellow marker = goal\nNo obstacles / no timeout / top view");
        if(!string.IsNullOrEmpty(LastSaved))GUILayout.Label("Last file:\n"+Path.GetFileName(LastSaved));GUILayout.EndArea();
    }
    void OnDisable(){Stop("RecordingStopped");Time.timeScale=oldScale;Time.fixedDeltaTime=oldFixed;}
}
