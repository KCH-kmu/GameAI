using System.Collections.Generic;
using UnityEngine;

// Check-scene only (not part of the submission): records every finished episode (spawn, outcome, seconds) to JSON.
// Observes public counters only; does not change rewards, positions or actions.
public class MazeEpisodeLog : MonoBehaviour
{
    public FP_0000000_Agent Agent;
    public GAI_FP_5973377_Agent SubmitAgent;
    public string OutputPath = "Diagnostics/ObstacleTraining/check-scene-episodes.json";
    readonly List<object> rows = new List<object>();
    int seen;
    float startRealtime;

    void Start() { startRealtime = Time.realtimeSinceStartup; }

    void Update()
    {
        int done; int spawn; string outcome; float seconds;
        if (SubmitAgent != null)
        {
            done = SubmitAgent.GoalsReached + SubmitAgent.Falls + SubmitAgent.ObstacleHits + SubmitAgent.Timeouts;
            spawn = SubmitAgent.LastCompletedSpawnIndex + 1; outcome = SubmitAgent.LastOutcome; seconds = SubmitAgent.LastEpisodeSeconds;
        }
        else if (Agent != null)
        {
            done = Agent.GoalsReached + Agent.Falls + Agent.ObstacleHits + Agent.Timeouts;
            spawn = Agent.LastCompletedSpawnIndex + 1; outcome = Agent.LastOutcome; seconds = Agent.LastEpisodeSeconds;
        }
        else return;
        if (done == seen) return;
        seen = done;
        rows.Add(new { episode = done, spawn, outcome, seconds, realtime = Time.realtimeSinceStartup - startRealtime, timeScale = Time.timeScale });
        System.IO.File.WriteAllText(OutputPath, Newtonsoft.Json.JsonConvert.SerializeObject(rows, Newtonsoft.Json.Formatting.Indented));
    }
}
