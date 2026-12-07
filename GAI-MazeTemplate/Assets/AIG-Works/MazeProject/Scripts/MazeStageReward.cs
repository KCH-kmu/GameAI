using System;
using System.Collections.Generic;
using UnityEngine;

// Reward bookkeeping only. Never supplies observations, directions or movement.
public sealed class MazeStageReward
{
    readonly List<Bounds> walls = new List<Bounds>();
    readonly Bounds floor;
    readonly Rect middle, inner;
    readonly Rect[] regions;
    Vector3 previous;
    int candidate = -1;
    bool entryArmed;
    float dwell;
    public int HighestRegion { get; private set; }
    public int Payments { get; private set; }
    public float TotalReward { get; private set; }
    public Rect Middle => middle;
    public Rect Inner => inner;

    public MazeStageReward(Transform environment, Collider ground, bool fourStages=false)
    {
        floor = ground.bounds;
        var named = new Dictionary<string, Bounds>();
        foreach (var c in environment.GetComponentsInChildren<Collider>(true))
            if (c.CompareTag("wall")) { walls.Add(c.bounds); named.Add(c.name, c.bounds); }
        // Boundaries join actual wall ends across the two traversable openings.
        // Middle: left/right openings. Inner: upper/lower openings.
        middle = Rect.MinMaxRect(named["Cube (7)"].center.x, named["Cube (6)"].center.z,
                                 named["Cube (8)"].center.x, named["Cube (9)"].center.z);
        inner = Rect.MinMaxRect(named["Cube (2)"].center.x, named["Cube (5)"].center.z,
                                named["Cube (3)"].center.x, named["Cube (4)"].center.z);
        if (!middle.Contains(inner.min) || !middle.Contains(inner.max))
            throw new InvalidOperationException("Stage topology differs from reviewed maze");
        if(fourStages){
            var outer=Rect.MinMaxRect(named["Cube (10)"].center.x,named["Cube (13)"].center.z,named["Cube (11)"].center.x,named["Cube (16)"].center.z);
            var core=Rect.MinMaxRect(named["Cube"].min.x-.5f,named["Cube (1)"].center.z,named["Cube"].max.x+.5f,named["Cube"].center.z);
            regions=new[]{outer,middle,inner,core};
            var goal=environment.Find("Goal");if(goal==null||!Inside(core,goal.position,.15f))throw new InvalidOperationException("Goal outside brown region");
        }else regions=new[]{middle,inner};
    }

    static bool Inside(Rect r, Vector3 p, float margin)
        => p.x > r.xMin + margin && p.x < r.xMax - margin && p.z > r.yMin + margin && p.z < r.yMax - margin;

    public int Region(Vector3 p)
    {
        if (p.x < floor.min.x + .5f || p.x > floor.max.x - .5f ||
            p.z < floor.min.z + .5f || p.z > floor.max.z - .5f ||
            p.y < floor.max.y || p.y > floor.max.y + 3f) return -1;
        foreach (var b in walls)
            if (p.x >= b.min.x - .45f && p.x <= b.max.x + .45f &&
                p.z >= b.min.z - .45f && p.z <= b.max.z + .45f) return -1;
        // Neutral bands prevent floating point jitter from counting as entry.
        for(int i=regions.Length-1;i>=0;i--){
            if(Inside(regions[i],p,.15f))return i+1;
            if(Inside(regions[i],p,-.15f))return -1;
        }
        return 0;
    }

    public void Reset(Vector3 position)
    {
        previous = position; int region = Region(position);
        // Starting in an interior diagnostic state never earns skipped stages.
        HighestRegion = Math.Max(0, region);
        entryArmed = region >= 0;
        Payments = 0; TotalReward = 0; candidate = -1; dwell = 0;
    }

    public float Observe(Vector3 position, float dt)
    {
        var delta = position - previous;
        bool valid = dt > 0 && dt <= .1f && delta.magnitude <= 8f * dt + .02f;
        if (valid && delta.sqrMagnitude > 0)
            foreach (var original in walls)
            {
                // Reject crossing solid walls, not the expanded clearance envelope.
                // Touching that envelope at a traversable corner is legal movement.
                var b = original;
                float hit;
                if (b.IntersectRay(new Ray(previous, delta.normalized), out hit) && hit <= delta.magnitude)
                { valid = false; break; }
            }
        previous = position;
        int region = Region(position);
        if (!valid) { candidate = -1; dwell = 0; entryArmed = false; return 0; }
        if (region < 0) { candidate = -1; dwell = 0; return 0; }
        // Neutral boundary/clearance samples must not erase a legitimate approach.
        // A teleport or wall crossing stays disarmed until returning to an earned region.
        if (region <= HighestRegion) entryArmed = true;
        if (region == HighestRegion + 1 && entryArmed)
        {
            if (candidate != region) { candidate = region; dwell = 0; }
            dwell += dt;
            if (dwell >= .1f)
            {
                HighestRegion = region; Payments++; TotalReward += .1f;
                candidate = -1; dwell = 0;
                return .1f;
            }
        }
        else { candidate = -1; dwell = 0; }
        return 0;
    }
}
