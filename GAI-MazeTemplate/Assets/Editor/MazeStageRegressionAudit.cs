using System;
using System.IO;
using UnityEngine;
using Newtonsoft.Json.Linq;
public static class MazeStageRegressionAudit
{
    public static string Run()
    {
        if(Application.isPlaying)throw new Exception("Edit mode only");
        var a=UnityEngine.Object.FindFirstObjectByType<FP_0000000_Agent>();var e=a.transform.parent;
        var ground=e.Find("Maze/Ground").GetComponent<Collider>();var result=new JArray();
        var fixtures=JArray.Parse(File.ReadAllText("Diagnostics/Human80kRepair/stage-regression-paths.json"));
        foreach(var f in fixtures){
            var old=new MazeStageRewardBefore(e,ground);var fixedReward=new MazeStageReward(e,ground);
            Vector3 previous=Vector3.zero;bool first=true;
            foreach(var v in (JArray)f["positions"]){
                var p=e.position+new Vector3((float)v[0],(float)v[1],(float)v[2]);
                if(first){old.Reset(p);fixedReward.Reset(p);previous=p;first=false;continue;}
                for(int j=1;j<=5;j++){var sample=Vector3.Lerp(previous,p,j/5f);old.Observe(sample,.02f);fixedReward.Observe(sample,.02f);}
                previous=p;
            }
            for(int j=0;j<10;j++){old.Observe(previous,.02f);fixedReward.Observe(previous,.02f);}
            if(fixedReward.HighestRegion!=2 || fixedReward.Payments!=2)throw new Exception("Known goal path still misses stages");
            result.Add(new JObject{{"source",f["source"]},{"recorded_stage",f["recorded_stage"]},{"old_replay_stage",old.HighestRegion},{"new_replay_stage",fixedReward.HighestRegion},{"old_reward",old.TotalReward},{"new_reward",fixedReward.TotalReward}});
        }
        // Persistent anti-teleport guard, beyond the first rejected frame.
        var r=new MazeStageReward(e,ground);var start=e.position+new Vector3(-12,1.05f,5);
        r.Reset(start);var inside=e.position+new Vector3(-10,1.05f,5);r.Observe(inside,.02f);
        for(int j=0;j<100;j++)r.Observe(inside,.02f);
        if(r.Payments!=0)throw new Exception("Delayed teleport payout");
        var output=new JObject{{"passed",true},{"interpolated_recorded_paths",result},{"teleport_followed_by_100_stationary_ticks_pays_zero",true}};
        File.WriteAllText("Diagnostics/Human80kRepair/stage-regression.json",output.ToString());return output.ToString();
    }
}
