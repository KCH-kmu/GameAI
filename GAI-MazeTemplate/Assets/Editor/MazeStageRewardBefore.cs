using System;
using System.Collections.Generic;
using UnityEngine;

// Reward bookkeeping only. Never supplies observations, directions or movement.
public sealed class MazeStageRewardBefore
{
    readonly List<Bounds> walls = new List<Bounds>();
    readonly Bounds floor;
    readonly Rect middle, inner;
    Vector3 previous;
    int lastRegion, candidate = -1;
    float dwell;
    public int HighestRegion { get; private set; }
    public int Payments { get; private set; }
    public float TotalReward { get; private set; }
    public Rect Middle => middle;
    public Rect Inner => inner;

    public MazeStageRewardBefore(Transform environment, Collider ground)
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
        if (Inside(inner, p, .15f)) return 2;
        if (Inside(inner, p, -.15f)) return -1;
        if (Inside(middle, p, .15f)) return 1;
        if (Inside(middle, p, -.15f)) return -1;
        return 0;
    }

    public void Reset(Vector3 position)
    {
        previous = position; lastRegion = Region(position);
        // Starting in an interior diagnostic state never earns skipped stages.
        HighestRegion = Math.Max(0, lastRegion);
        Payments = 0; TotalReward = 0; candidate = -1; dwell = 0;
    }

    public float Observe(Vector3 position, float dt)
    {
        var delta = position - previous;
        bool valid = dt > 0 && dt <= .1f && delta.magnitude <= 8f * dt + .02f;
        if (valid && delta.sqrMagnitude > 0)
            foreach (var original in walls)
            {
                var b = original; b.Expand(new Vector3(.9f, 0, .9f));
                float hit;
                if (b.IntersectRay(new Ray(previous, delta.normalized), out hit) && hit <= delta.magnitude)
                { valid = false; break; }
            }
        previous = position;
        int region = Region(position);
        if (!valid) { candidate = -1; dwell = 0; lastRegion = -1; return 0; }
        if (region < 0) { dwell = 0; return 0; }
        if (region == HighestRegion + 1 && (lastRegion == HighestRegion || candidate == region))
        {
            if (candidate != region) { candidate = region; dwell = 0; }
            dwell += dt;
            if (dwell >= .1f)
            {
                HighestRegion = region; Payments++; TotalReward += .1f;
                lastRegion = region; candidate = -1; dwell = 0;
                return .1f;
            }
        }
        else { candidate = -1; dwell = 0; }
        lastRegion = region;
        return 0;
    }
}
