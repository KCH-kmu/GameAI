using System;
using System.IO;
using System.Collections.Generic;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Unity.MLAgents.Policies;
public static class MazeFourStageExperiment
{
    public static string Prepare(int round){
        MazeIntegratedTrainingSetup.Prepare(round);
        var agents=UnityEngine.Object.FindObjectsByType<FP_0000000_Agent>(FindObjectsSortMode.None);
        foreach(var a in agents){var so=new SerializedObject(a);so.FindProperty("fourStageRewards").boolValue=true;so.ApplyModifiedPropertiesWithoutUndo();PrefabUtility.RecordPrefabInstancePropertyModifications(a);}
        EditorSceneManager.SaveScene(UnityEngine.SceneManagement.SceneManager.GetActiveScene());
        return "16 parallel agents,8 starts,4 stage rewards, direct policy control";
    }
    static void Walk(MazeStageReward r,ref Vector3 p,Vector3 target){
        var from=p;int n=Mathf.Max(1,Mathf.CeilToInt(Vector3.Distance(p,target)/.08f));
        for(int i=1;i<=n;i++)r.Observe(Vector3.Lerp(from,target,(float)i/n),.02f);
        p=target;for(int i=0;i<8;i++)r.Observe(p,.02f);
    }
    public static string Audit(){
        if(Application.isPlaying)throw new Exception("Stop first");
        var a=UnityEngine.Object.FindFirstObjectByType<FP_0000000_Agent>();var e=a.transform.parent;var floor=e.Find("Maze/Ground").GetComponent<Collider>();var goal=e.Find("Goal");
        var route=new MazeRouteReward(e,floor,goal);var checks=new List<object>();
        foreach(Transform spawn in e.Find("SpawnPoints")){
            var r=new MazeStageReward(e,floor,true);var p=new Vector3(spawn.position.x,1.05f,spawn.position.z);r.Reset(p);
            var path=new List<Vector3>();foreach(var q in route.Path(p))path.Add(new Vector3(q.x,1.05f,q.z));
            foreach(var q in path)Walk(r,ref p,q);
            if(r.Payments!=4||Mathf.Abs(r.TotalReward-.4f)>.00001f)throw new Exception(spawn.name+" payments="+r.Payments);
            for(int j=0;j<3;j++){for(int i=path.Count-1;i>=0;i--)Walk(r,ref p,path[i]);foreach(var q in path)Walk(r,ref p,q);}
            if(r.Payments!=4)throw new Exception("Repeated boundary rewards");
            r.Reset(goal.position);for(int i=0;i<10;i++)r.Observe(goal.position,.02f);if(r.Payments!=0)throw new Exception("Interior reset reward");
            r.Reset(spawn.position);r.Observe(goal.position,.02f);if(r.Payments!=0)throw new Exception("Teleport reward");
            checks.Add(new{spawn=spawn.name,ordered_four_entries=true,repeated_route_capped=true,reset_and_teleport_zero=true});
        }
        var report=Newtonsoft.Json.JsonConvert.SerializeObject(new{passed=true,checks,test_positions_only=true,runtime_route=false});
        Directory.CreateDirectory("Diagnostics/FourStagePPO");File.WriteAllText("Diagnostics/FourStagePPO/reward-audit.json",report);return report;
    }
}
