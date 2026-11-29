using UnityEngine;

// Synthetic expert for DEMONSTRATION SCENES ONLY. Not a learned policy.
// Outputs the same two force actions as a human heuristic. No physics overrides.
public class Class20AutoDemo : MonoBehaviour
{
    public int EpisodeLimit = 6;
    public int Seed = 73019;
    public bool WideEdgeLayouts = false;
    public int EpisodesStarted { get; private set; }
    public bool Pushing { get; private set; }
    public float Offset { get; private set; }
    PushBallAgent agent;
    Rigidbody body;
    float radius = 1.35f;

    public void GetLayout(out Vector3 a, out Vector3 b, out Vector3 g)
    {
        agent=GetComponent<PushBallAgent>(); body=GetComponent<Rigidbody>();
        float[] angles={30f,-30f,60f,-60f,90f,-90f,120f,-120f,150f,-150f};
        int i=EpisodesStarted++;
        Offset=angles[i%angles.Length]; Pushing=false;
        var rng=new System.Random(Seed+i/2*7919);
        float heading=(float)rng.NextDouble()*360f;
        var q=Quaternion.Euler(0,heading,0);
        b=new Vector3((float)rng.NextDouble()-0.5f,0.5f,(float)rng.NextDouble()-0.5f);
        g=b+q*Vector3.right*(2.5f+(float)rng.NextDouble()*0.6f);g.y=0.05f;
        a=b+q*Quaternion.Euler(0,Offset,0)*Vector3.left*(1.8f+(float)rng.NextDouble()*0.6f);
        if(WideEdgeLayouts)
        {
            // Separate opt-in dataset: 75% CCW, 25% CW; long and edge starts.
            Offset=(i%4==3 ? -1f : 1f)*(30f+(float)rng.NextDouble()*120f);
            bool found=false;
            for(int attempt=0;attempt<10000;attempt++)
            {
                q=Quaternion.Euler(0,(float)rng.NextDouble()*360f,0);
                b=new Vector3((float)rng.NextDouble()*5f-2.5f,0.5f,(float)rng.NextDouble()*5f-2.5f);
                g=b+q*Vector3.right*(2.5f+(float)rng.NextDouble()*2f);g.y=0.05f;
                a=b+q*Quaternion.Euler(0,Offset,0)*Vector3.left*(3f+(float)rng.NextDouble()*2f);
                Vector3 staging=b-q*Vector3.right*1.35f;
                bool inside=Mathf.Abs(a.x)<4f&&Mathf.Abs(a.z)<4f&&Mathf.Abs(g.x)<3.5f&&Mathf.Abs(g.z)<3.5f&&Mathf.Abs(staging.x)<3.7f&&Mathf.Abs(staging.z)<3.7f;
                bool edge=i%2==0 || Mathf.Max(Mathf.Abs(a.x),Mathf.Abs(a.z))>3.3f;
                if(inside&&edge){found=true;break;}
            }
            if(!found)throw new System.InvalidOperationException("No safe wide demo layout");
        }
        var probe=GetComponent<PushBallDiagnosticProbe>();
        if(probe!=null){probe.UseCustomLayout=true;probe.UseRandomStage20=false;probe.StartAngle=Offset;probe.StartRadius=Vector3.Distance(a,b);}
        if(i>=EpisodeLimit)
        {
#if UNITY_EDITOR
            UnityEditor.EditorApplication.delayCall += Stop;
#endif
        }
    }
#if UNITY_EDITOR
    void Stop(){UnityEditor.EditorApplication.isPlaying=false;}
#endif
    static Vector2 Flat(Vector3 v){return new Vector2(v.x,v.z);}
    static Vector2 Rotate(Vector2 v,float radians){float c=Mathf.Cos(radians),s=Mathf.Sin(radians);return new Vector2(c*v.x-s*v.y,s*v.x+c*v.y);}
    public Vector2 Command()
    {
        if(EpisodesStarted>EpisodeLimit)return Vector2.zero;
        Vector2 a=Flat(transform.localPosition),b=Flat(agent.Ball.transform.localPosition);
        Vector2 goal=Flat(agent.Target.localPosition),direction=(goal-b).normalized;
        Vector2 offset=a-b,behind=-direction;
        float error=Vector2.Angle(offset,behind),distance=offset.magnitude;
        Vector2 desiredVelocity;
        if(!Pushing && error<5f && distance<1.46f)Pushing=true;
        if(Pushing && (error>30f || distance>1.9f))Pushing=false;
        if(!Pushing)
        {
            Vector2 staging=b+behind*radius;
            float signed=Vector2.SignedAngle(offset,behind)*Mathf.Deg2Rad;
            float tangent=Mathf.Acos(Mathf.Clamp(radius/Mathf.Max(radius,distance),0f,1f));
            Vector2 waypoint=staging;
            if(Mathf.Abs(signed)>tangent+0.03f)
            {
                // Follow a tangent then a short arc on the safe circle.
                float turn=Mathf.Sign(signed)*Mathf.Min(Mathf.Abs(signed),Mathf.Max(tangent,0.18f));
                waypoint=b+Rotate(offset.normalized,turn)*radius;
            }
            Vector2 delta=waypoint-a;
            desiredVelocity=Vector2.ClampMagnitude(delta*3f,1.4f);
        }
        else
        {
            Vector2 ballVelocity=Flat(agent.Ball.linearVelocity);
            Vector2 lateral=ballVelocity-direction*Vector2.Dot(ballVelocity,direction);
            Vector2 position=b-direction*1.0f-lateral*0.2f;
            desiredVelocity=Vector2.ClampMagnitude((position-a)*3f+direction*0.85f+ballVelocity*0.3f,1.3f);
        }
        Vector2 force=(desiredVelocity-Flat(body.linearVelocity))*5f*body.mass/agent.MoveForce;
        return new Vector2(Mathf.Clamp(force.x,-1,1),Mathf.Clamp(force.y,-1,1));
    }
    void OnGUI()
    {
        var style=new GUIStyle(GUI.skin.label){fontSize=18};style.normal.textColor=Color.white;
        GUI.Box(new Rect(8,8,560,65),"");
        GUI.Label(new Rect(18,13,540,60),"SYNTHETIC EXPERT DEMO — NOT TRAINED MODEL\nEpisode "+EpisodesStarted+" / "+EpisodeLimit+" | "+(Pushing?"PUSH":"SAFE SHORT APPROACH"),style);
    }
}
