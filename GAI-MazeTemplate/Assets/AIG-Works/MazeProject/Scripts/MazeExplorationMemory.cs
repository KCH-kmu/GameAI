using System.Collections.Generic;
using UnityEngine;
using Unity.MLAgents.Sensors;

// Observations only: never chooses a destination, changes rewards or restricts movement.
public class MazeExplorationMemory:MonoBehaviour
{
    public const int FrameSize=57, VectorSize=14+4*FrameSize;
    public static readonly float[] Distances={.75f,1.5f,3f};
    readonly List<float[]> history=new List<float[]>();
    readonly List<float> times=new List<float>();
    Vector2 lastAction;Vector3 previous;bool havePrevious;
    public void ResetMemory(){history.Clear();times.Clear();lastAction=Vector2.zero;havePrevious=false;}
    public void Applied(Vector2 action){lastAction=action;}
    public static float[] Probe(Vector3 position,Collider ground,Transform environment)
    {
        var data=new float[48];
        for(int i=0;i<8;i++){
            float angle=i*Mathf.PI*.25f;var direction=new Vector3(Mathf.Cos(angle),0,Mathf.Sin(angle));
            float nearest=float.PositiveInfinity;
            foreach(var h in Physics.SphereCastAll(position,.45f,direction,3f,~0,QueryTriggerInteraction.Ignore))
                if(h.collider.CompareTag("wall")&&h.collider.transform.IsChildOf(environment))nearest=Mathf.Min(nearest,h.distance);
            for(int d=0;d<3;d++){
                RaycastHit hit;int k=d*8+i;
                data[k]=ground.Raycast(new Ray(position+direction*Distances[d]+Vector3.up,Vector3.down),out hit,4)?1:0;
                data[24+k]=nearest<=Distances[d]?1:0;
            }
        }
        return data;
    }
    // Reference retained for numerical equivalence checks, never used by the policy.
    public static float[] ProbeReference(Vector3 position,Collider ground,Transform environment)
    {
        var data=new float[48];
        for(int d=0;d<3;d++)for(int i=0;i<8;i++){
            float angle=i*Mathf.PI*.25f;var direction=new Vector3(Mathf.Cos(angle),0,Mathf.Sin(angle));
            RaycastHit hit;int k=d*8+i;
            data[k]=ground.Raycast(new Ray(position+direction*Distances[d]+Vector3.up,Vector3.down),out hit,4)?1:0;
            foreach(var h in Physics.SphereCastAll(position,.45f,direction,Distances[d],~0,QueryTriggerInteraction.Ignore))
                if(h.collider.CompareTag("wall")&&h.collider.transform.IsChildOf(environment)){data[24+k]=1;break;}
        }
        return data;
    }
    public void Append(VectorSensor sensor,Collider ground)
    {
        var body=GetComponent<Rigidbody>();var position=body.position;var frame=new float[FrameSize];
        Probe(position,ground,transform.parent).CopyTo(frame,0);
        frame[48]=lastAction.x;frame[49]=lastAction.y;
        var delta=havePrevious?position-previous:Vector3.zero;frame[50]=delta.x/3;frame[51]=delta.z/3;
        frame[52]=body.linearVelocity.x/6;frame[53]=body.linearVelocity.z/6;
        var local=position-ground.bounds.center;frame[54]=local.x/30;frame[55]=local.z/30;frame[56]=1;
        previous=position;havePrevious=true;float now=Time.fixedTime;
        sensor.AddObservation(frame);
        for(int lag=1;lag<=3;lag++){
            int found=-1;for(int j=history.Count-1;j>=0;j--)if(times[j]<=now-lag*.5f+.001f){found=j;break;}
            sensor.AddObservation(found>=0?history[found]:new float[FrameSize]);
        }
        history.Add(frame);times.Add(now);
        while(times.Count>0&&times[0]<now-2){times.RemoveAt(0);history.RemoveAt(0);}
    }
}
