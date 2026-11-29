using UnityEngine;
using System;
using System.IO;

// Optional recorder for the separate diagnostic scene. No control or reward changes.
public class PushBallDiagnosticProbe : MonoBehaviour
{
    public int LayoutIndex;
    public int Repetitions = 3;
    public bool UseCustomLayout;
    public bool UseRandomStage20;
    public bool UseWideEdge19;
    public int RandomSeed = 20261116;
    public float StartAngle;
    public float StartRadius = 2f;
    public string ModelLabel = "unspecified";
    public int CompletedEpisodes { get; private set; }
    static string runDirectory;
    StreamWriter writer;
    int episode = -1;
    float startTime;
    [Serializable] class Row
    {
        public string kind, model;
        public float startAngle, startRadius;
        public int layout, episode, step;
        public float t;
        public Vector3 agent, ball, goal, velocity, ballVelocity, force;
        public float actionX, actionZ;
        public bool success, fell, timeout;
    }
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    static void ResetSession() { runDirectory = null; }
    public void BeginEpisode(bool success, bool fell, bool timeout)
    {
        if (writer == null && episode < 0)
        {
            if (runDirectory == null)
                runDirectory = Path.GetFullPath(Path.Combine(Application.dataPath,
                    "../Diagnostics/" + DateTime.Now.ToString("yyyyMMdd-HHmmss")));
            Directory.CreateDirectory(runDirectory);
            writer = new StreamWriter(Path.Combine(runDirectory, transform.parent.name + ".jsonl"));
        }
        if (episode >= 0 && episode < Repetitions && writer != null)
        {
            Write(new Row { kind="end", layout=LayoutIndex, episode=episode,
                t=Time.fixedTime-startTime, success=success, fell=fell, timeout=timeout });
            CompletedEpisodes++;
            writer.Flush();
        }
        episode++;
        startTime=Time.fixedTime;
        if (episode >= Repetitions && writer != null) { writer.Dispose(); writer=null; }
    }
    public void GetLayout(out Vector3 agent, out Vector3 ball, out Vector3 goal)
    {
        if (UseWideEdge19)
        {
            int i=LayoutIndex*Repetitions+episode;
            var rng=new System.Random(RandomSeed+i*7919);
            float angle=(i%4==3?-1f:1f)*(30f+(float)rng.NextDouble()*120f);
            for(int attempt=0;attempt<10000;attempt++)
            {
                var q=Quaternion.Euler(0,(float)rng.NextDouble()*360f,0);
                ball=new Vector3((float)rng.NextDouble()*5f-2.5f,0.5f,(float)rng.NextDouble()*5f-2.5f);
                goal=ball+q*Vector3.right*(2.5f+(float)rng.NextDouble()*2f);goal.y=0.05f;
                agent=ball+q*Quaternion.Euler(0,angle,0)*Vector3.left*(3f+(float)rng.NextDouble()*2f);
                Vector3 staging=ball-q*Vector3.right*1.35f;
                bool inside=Mathf.Abs(agent.x)<4f&&Mathf.Abs(agent.z)<4f&&Mathf.Abs(goal.x)<3.5f&&Mathf.Abs(goal.z)<3.5f&&Mathf.Abs(staging.x)<3.7f&&Mathf.Abs(staging.z)<3.7f;
                if(inside&&(i%2==0||Mathf.Max(Mathf.Abs(agent.x),Mathf.Abs(agent.z))>3.3f))return;
            }
            throw new InvalidOperationException("No wide holdout layout");
        }
        if (UseRandomStage20)
        {
            // Per-layout local RNG makes paired models see identical starts,
            // regardless of how quickly either model finishes an episode.
            var rng = new System.Random(RandomSeed + LayoutIndex * 100003 + episode * 997);
            ball = RandomPoint(rng, 2f);
            do { goal = RandomPoint(rng, 3.5f); }
            while (Vector2.Distance(new Vector2(ball.x,ball.z),new Vector2(goal.x,goal.z)) < 2f);
            do { agent = RandomPoint(rng, 3.5f); }
            while (Vector2.Distance(new Vector2(agent.x,agent.z),new Vector2(ball.x,ball.z)) < 1.5f
                || Vector2.Distance(new Vector2(agent.x,agent.z),new Vector2(goal.x,goal.z)) < 1.5f);
            return;
        }
        ball=new Vector3(0f,0.5f,0f);
        goal=new Vector3(2.5f,0.05f,0f);
        agent=ball + Quaternion.Euler(0f, (UseCustomLayout ? StartAngle : (LayoutIndex % 8)*45f), 0f)*new Vector3(-(UseCustomLayout ? StartRadius : 2f),0f,0f);
    }
    static Vector3 RandomPoint(System.Random rng, float range)
    {
        return new Vector3((float)(rng.NextDouble()*2-1)*range, 0.5f,
            (float)(rng.NextDouble()*2-1)*range);
    }
    public void Record(Vector3 agent, Vector3 ball, Vector3 goal, Vector3 velocity,
        Vector3 ballVelocity, float actionX, float actionZ, Vector3 force, int step)
    {
        if (writer == null || episode >= Repetitions) return;
        Write(new Row { kind="step", layout=LayoutIndex, episode=episode, step=step,
            t=Time.fixedTime-startTime, agent=agent, ball=ball, goal=goal,
            velocity=velocity, ballVelocity=ballVelocity, actionX=actionX, actionZ=actionZ, force=force });
    }
    void Write(Row row)
    {
        row.model = ModelLabel;
        row.startAngle = UseCustomLayout ? StartAngle : (LayoutIndex % 8)*45f;
        row.startRadius = UseCustomLayout ? StartRadius : 2f;
        writer.WriteLine(JsonUtility.ToJson(row));
    }
    void OnDisable() { if(writer!=null) { writer.Dispose(); writer=null; } }
}
