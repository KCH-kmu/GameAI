using System.Collections.Generic;
using UnityEngine;
// Hybrid controller: static maze + complete obstacle swept-volume planning.
// The policy controls speed/stop; this controller tracks the planned corners.
public sealed class MazeSafeFollower
{
    readonly MazeRouteReward planner;
    List<Vector3> points;
    int next;
    public MazeSafeFollower(Transform environment, Collider floor, Transform goal)
    { planner = new MazeRouteReward(environment, floor, goal, true); }
    public void Reset(Vector3 position) { points = planner.Path(position); next = 0; }
    Vector2 Delta(Vector3 position)
    {
        if(points == null || points.Count == 0) return Vector2.zero;
        Vector2 delta = new Vector2(points[next].x-position.x, points[next].z-position.z);
        while(next < points.Count-1 && delta.magnitude < 0.035f)
        {
            next++;
            delta = new Vector2(points[next].x-position.x, points[next].z-position.z);
        }
        return delta;
    }
    public Vector2 Guidance(Vector3 position) { return Delta(position).normalized; }
    public Vector2 Velocity(Vector3 position, float policySpeed, float dt)
    {
        var delta = Delta(position);
        return Vector2.ClampMagnitude(delta/Mathf.Max(dt,0.001f), Mathf.Clamp01(policySpeed)*3.6f);
    }
}
