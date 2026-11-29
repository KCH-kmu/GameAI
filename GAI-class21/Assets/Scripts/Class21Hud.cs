using System;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;

public class Class21Hud : MonoBehaviour
{
    public string mode = "PRETRAINED DEMO";
    public bool manual;
    WallJumpAgent[] agents;
    Camera view;
    Vector3 overviewPosition;
    Quaternion overviewRotation;
    float overviewSize;
    GUIStyle titleStyle, textStyle;
    float startTime;
    bool smoke;
    bool capture;
    bool done;
    bool trainerSmoke;

    void Start()
    {
        agents = FindObjectsByType<WallJumpAgent>().OrderBy(a => a.transform.position.x).ToArray();
        view = Camera.main;
        overviewPosition = view.transform.position;
        overviewRotation = view.transform.rotation;
        overviewSize = view.orthographicSize;
        startTime = Time.realtimeSinceStartup;
        smoke = Environment.GetCommandLineArgs().Contains("-class21Smoke");
        trainerSmoke = Environment.GetCommandLineArgs().Contains("-class21TrainerSmoke");
        capture = Environment.GetCommandLineArgs().Contains("-class21Capture");
        if (smoke) { Time.timeScale = 20; Application.targetFrameRate = -1; }
    }

    void Update()
    {
        if (trainerSmoke && (File.Exists("Diagnostics/training-smoke.done") || Time.realtimeSinceStartup - startTime > 180))
        {
            bool passed = File.Exists("Diagnostics/training-smoke.done");
#if UNITY_EDITOR
            UnityEditor.EditorApplication.Exit(passed ? 0 : 3);
#else
            Application.Quit(passed ? 0 : 3);
#endif
            return;
        }
        if (!smoke || done) return;
        if (capture && Time.realtimeSinceStartup - startTime > 3)
        {
            Directory.CreateDirectory("Diagnostics");
            ScreenCapture.CaptureScreenshot(Path.GetFullPath("Diagnostics/walljump-preview.png"));
            capture = false;
        }
        if (agents.All(a => a.CompletedEpisodes >= 8) || Time.realtimeSinceStartup - startTime > 90)
        {
            done = true;
            var result = new SmokeReport {
                source = "Bundled Unity ML-Agents pretrained models, not newly trained",
                seconds = Time.realtimeSinceStartup - startTime,
                agents = agents.Select(a => new AgentResult {
                    configuration = a.forcedConfiguration,
                    behavior = a.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().BehaviorName,
                    episodes = a.CompletedEpisodes, successes = a.Successes, falls = a.Falls, timeouts = a.Timeouts,
                    lastReward = a.LastEpisodeReward
                }).ToArray()
            };
            Directory.CreateDirectory("Diagnostics");
            File.WriteAllText("Diagnostics/playmode-smoke.json", JsonUtility.ToJson(result, true));
            bool pass = agents.All(a => a.Successes > 0);
            Debug.Log("CLASS21_SMOKE_" + (pass ? "PASS" : "FAIL") + " " + JsonUtility.ToJson(result));
#if UNITY_EDITOR
            UnityEditor.EditorApplication.Exit(pass ? 0 : 2);
#else
            Application.Quit(pass ? 0 : 2);
#endif
        }
    }

    void OnGUI()
    {
        if (agents == null) return;
        if (titleStyle == null)
        {
            titleStyle = new GUIStyle(GUI.skin.label) { fontSize = 22, fontStyle = FontStyle.Bold };
            titleStyle.normal.textColor = new Color(.50f, .85f, 1f);
            textStyle = new GUIStyle(GUI.skin.label) { fontSize = 14 };
        }
        GUI.Box(new Rect(12, 12, 570, manual ? 200 : 165), "");
        GUILayout.BeginArea(new Rect(26, 20, 545, 190));
        GUILayout.Label("CLASS 21  /  WALL JUMP", titleStyle);
        GUILayout.Label(mode + "  |  SmallWallJump + BigWallJump", textStyle);
        GUILayout.Label("Goal +1   /   Step -0.005   /   Fall -0.01", textStyle);
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("Overview")) Focus(-1);
        for (int i = 0; i < Math.Min(agents.Length, 3); i++)
            if (GUILayout.Button(new[] { "No wall", "Small wall", "Big wall" }[i])) Focus(i);
        if (GUILayout.Button(Time.timeScale == 0 ? "Resume" : "Pause")) Time.timeScale = Time.timeScale == 0 ? 1 : 0;
        GUILayout.EndHorizontal();
        GUILayout.Label("Success " + agents.Sum(a => a.Successes) + "    Falls " + agents.Sum(a => a.Falls) + "    Timeout " + agents.Sum(a => a.Timeouts), textStyle);
        if (manual)
        {
            GUILayout.Label("W/S move | A/D turn | Q/E strafe | SPACE jump", textStyle);
            GUILayout.BeginHorizontal();
            for (int i = 0; i < 3; i++)
                if (GUILayout.Button("Practice " + new[] { "no wall", "small wall", "big wall" }[i]))
                { agents[0].forcedConfiguration = i; agents[0].EndEpisode(); }
            GUILayout.EndHorizontal();
        }
        GUILayout.EndArea();
        if (!manual && agents.Length == 3)
        {
            for (int i = 0; i < 3; i++)
            {
                var x = 12 + i * (Screen.width - 24) / 3f;
                GUI.Box(new Rect(x, Screen.height - 60, (Screen.width - 36) / 3f, 48),
                    new[] { "NO WALL / SmallWallJump", "SMALL WALL / SmallWallJump", "BIG WALL / BigWallJump" }[i] +
                    "\nSuccess " + agents[i].Successes + " | Episodes " + agents[i].CompletedEpisodes);
            }
        }
    }

    void Focus(int index)
    {
        if (index < 0)
        {
            view.transform.SetPositionAndRotation(overviewPosition, overviewRotation);
            view.orthographicSize = overviewSize;
            return;
        }
        var center = agents[index].ground.transform.position;
        view.transform.position = center + new Vector3(0, 38, -36);
        view.transform.LookAt(center);
        view.orthographicSize = 23;
    }

    [Serializable] class SmokeReport { public string source; public float seconds; public AgentResult[] agents; }
    [Serializable] class AgentResult { public int configuration; public string behavior; public int episodes; public int successes; public int falls; public int timeouts; public float lastReward; }
}
