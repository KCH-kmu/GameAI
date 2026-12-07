using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

public static class MazeHumanStageAudit
{
    static Vector3 P(float x, float z) => new Vector3(x, 1.05f, z);
    static void Walk(MazeStageReward r, ref Vector3 p, Vector3 to)
    {
        int n = Mathf.Max(1, Mathf.CeilToInt(Vector3.Distance(p, to) / .08f));
        var from = p;
        for (int i = 1; i <= n; i++) r.Observe(Vector3.Lerp(from, to, (float)i/n), .02f);
        p = to;
        for (int i = 0; i < 8; i++) r.Observe(p, .02f);
    }
    static void Check(bool value, string name, List<string> passed)
    { if (!value) throw new Exception("Stage audit failed: " + name); passed.Add(name); }

    public static string Run()
    {
        if (Application.isPlaying) throw new Exception("Edit-mode audit only");
        var agent = UnityEngine.Object.FindFirstObjectByType<FP_0000000_Agent>();
        var e = agent.transform.parent;
        var floor = e.Find("Maze/Ground").GetComponent<Collider>();
        var goal = e.Find("Goal");
        var checks = new List<string>(); var starts = new List<object>();
        var route = new MazeRouteReward(e, floor, goal);
        // Planner supplies test positions only, never runtime actions or policy inputs.
        foreach (Transform spawn in e.Find("SpawnPoints"))
        {
            var r = new MazeStageReward(e, floor);
            var p = P(spawn.position.x, spawn.position.z); r.Reset(p);
            Check(r.Region(p) == 0, spawn.name+"_starts_outer", checks);
            foreach (var target in route.Path(p)) Walk(r, ref p, P(target.x, target.z));
            Check(r.Payments == 2 && Mathf.Abs(r.TotalReward-.2f)<1e-6f, spawn.name+"_two_entries", checks);
            starts.Add(new {name=spawn.name, payments=r.Payments, total=r.TotalReward});
        }
        var reward = new MazeStageReward(e, floor); var pos = P(-12, 5); reward.Reset(pos);
        for (int i=0;i<100;i++) { Walk(reward,ref pos,P(-10,5)); Walk(reward,ref pos,P(-12,5)); }
        Check(reward.Payments==1 && Mathf.Abs(reward.TotalReward-.1f)<1e-6f,"100_middle_round_trips_pay_once",checks);
        Walk(reward,ref pos,P(-10,7)); Walk(reward,ref pos,P(3,7));
        for (int i=0;i<100;i++) { Walk(reward,ref pos,P(3,4)); Walk(reward,ref pos,P(3,7)); }
        Check(reward.Payments==2 && Mathf.Abs(reward.TotalReward-.2f)<1e-6f,"100_inner_round_trips_total_capped",checks);
        reward.Reset(P(0,0)); for(int i=0;i<20;i++)reward.Observe(P(0,0),.02f);
        Check(reward.Payments==0,"interior_reset_no_free_reward",checks);
        reward.Reset(P(-12,5)); reward.Observe(P(0,0),.02f);
        Check(reward.Payments==0,"teleport_cannot_skip_stages",checks);
        reward.Reset(P(-12,5)); pos=P(-12,5); Walk(reward,ref pos,P(-11.16f,5));
        for(int i=0;i<100;i++) {reward.Observe(P(-11.01f,5),.02f);reward.Observe(P(-10.99f,5),.02f);}
        Check(reward.Payments==0,"boundary_jitter_no_reward",checks);
        reward.Reset(P(12,5)); pos=P(12,5);Walk(reward,ref pos,P(10,5));
        Check(reward.Payments==0,"wall_crossing_no_reward",checks);
        reward.Reset(P(31,0)); for(int i=0;i<20;i++)reward.Observe(P(31,0),.02f);
        Check(reward.Payments==0,"outside_floor_no_reward",checks);
        reward.Reset(P(-12,5));pos=P(-12,5);Walk(reward,ref pos,P(-10,5));
        Check(reward.Payments==1,"new_episode_can_earn_again",checks);
        var result=Newtonsoft.Json.JsonConvert.SerializeObject(new {passed=true,training_steps=0,
            audit="Pure reward tests in edit mode; not physical success-rate evaluation",checks,starts,
            regions=new {middle=new[]{-11f,-9.5f,11f,9.5f},inner=new[]{-7f,-5.5f,7f,5.5f}}},Newtonsoft.Json.Formatting.Indented);
        Directory.CreateDirectory("Diagnostics/Human80kRepair");
        File.WriteAllText("Diagnostics/Human80kRepair/topology-audit.json",result);
        return result;
    }
}

