using UnityEngine;
using System.Collections.Generic;
// Static-wall shortest-path distance; moving obstacles remain sensed and penalized separately.
public sealed class MazeRouteReward
{
    readonly float Step;
    readonly Vector3 origin;
    readonly int n;
    readonly float[,] distance;
    public MazeRouteReward(Transform environment, Collider floor, Transform goal, bool avoidObstacleSweeps=false, float demonstrationWallExpansion=1.3f)
    {
        Step=avoidObstacleSweeps ? 0.25f : 0.5f; n=Mathf.RoundToInt(60f/Step)+1;
        origin=floor.bounds.center-new Vector3(30,0,30);
        distance=new float[n,n];
        var walls=new List<Bounds>();
        foreach(var c in environment.GetComponentsInChildren<Collider>())
            if(c.CompareTag("wall")){var b=c.bounds;b.Expand(new Vector3(avoidObstacleSweeps ? demonstrationWallExpansion : 1.1f,0,avoidObstacleSweeps ? demonstrationWallExpansion : 1.1f));walls.Add(b);}
        var sweeps=new List<Vector3>();
        if(avoidObstacleSweeps)foreach(var c in environment.GetComponentsInChildren<Collider>())if(c.CompareTag("obstacle"))sweeps.Add(c.bounds.center);
        for(int x=0;x<n;x++)for(int z=0;z<n;z++){
            var p=origin+new Vector3(x*Step,2,z*Step);bool blocked=x<2||z<2||x>=n-2||z>=n-2;
            foreach(var b in walls)if(p.x>=b.min.x&&p.x<=b.max.x&&p.z>=b.min.z&&p.z<=b.max.z){blocked=true;break;}
            foreach(var center in sweeps)if(new Vector2(Mathf.Max(0,Mathf.Abs(p.x-center.x)-0.6f),Mathf.Max(0,Mathf.Abs(p.z-center.z)-0.6f)).magnitude<3.1f){blocked=true;break;}
            distance[x,z]=blocked?-2:-1;
        }
        var g=Cell(goal.position);var queue=new Queue<Vector2Int>();distance[g.x,g.y]=0;queue.Enqueue(g);
        var dirs=new[]{Vector2Int.up,Vector2Int.down,Vector2Int.left,Vector2Int.right};
        while(queue.Count>0){var c=queue.Dequeue();foreach(var d in dirs){var v=c+d;if(v.x<0||v.y<0||v.x>=n||v.y>=n||distance[v.x,v.y]!=-1)continue;distance[v.x,v.y]=distance[c.x,c.y]+Step;queue.Enqueue(v);}}
    }
    public List<Vector3> Path(Vector3 start)
    {
        var c=Cell(start);var result=new List<Vector3>();
        if(distance[c.x,c.y]<0)throw new System.InvalidOperationException("No safe demonstration route");
        var dirs=new[]{Vector2Int.up,Vector2Int.down,Vector2Int.left,Vector2Int.right};
        while(distance[c.x,c.y]>0){var next=c;foreach(var d in dirs){var v=c+d;if(v.x>=0&&v.y>=0&&v.x<n&&v.y<n&&distance[v.x,v.y]>=0&&distance[v.x,v.y]<distance[next.x,next.y])next=v;}if(next==c)throw new System.InvalidOperationException("Disconnected route");result.Add(origin+new Vector3(next.x*Step,0,next.y*Step));c=next;}
        // Keep corners and final goal; straight runs do not need stop points.
        for(int i=result.Count-2;i>0;i--)if(Vector3.Cross(result[i]-result[i-1],result[i+1]-result[i]).sqrMagnitude<0.0001f)result.RemoveAt(i);
        return result;
    }
    public Vector2 Guidance(Vector3 position)
    {
        var c=Cell(position);
        if(distance[c.x,c.y]<0){float best=float.MaxValue;Vector3 nearest=position;for(int x=Mathf.Max(0,c.x-4);x<=Mathf.Min(n-1,c.x+4);x++)for(int z=Mathf.Max(0,c.y-4);z<=Mathf.Min(n-1,c.y+4);z++){if(distance[x,z]<0)continue;var p=origin+new Vector3(x*Step,0,z*Step);float d=new Vector2(p.x-position.x,p.z-position.z).sqrMagnitude;if(d<best){best=d;nearest=p;}}return new Vector2(nearest.x-position.x,nearest.z-position.z).normalized;}
        var path=Path(position);if(path.Count==0)return Vector2.zero;var target=path[Mathf.Min(1,path.Count-1)];return new Vector2(target.x-position.x,target.z-position.z).normalized;
    }
    Vector2Int Cell(Vector3 p){return new Vector2Int(Mathf.Clamp(Mathf.RoundToInt((p.x-origin.x)/Step),0,n-1),Mathf.Clamp(Mathf.RoundToInt((p.z-origin.z)/Step),0,n-1));}
    public float Distance(Vector3 p){var c=Cell(p);return distance[c.x,c.y];}
}
