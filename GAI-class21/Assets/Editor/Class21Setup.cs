using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Unity.InferenceEngine;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Sensors;
using Unity.MLAgentsExamples;

public static class Class21Setup
{
    const string Example = "Assets/ML-Agents/Examples/WallJump/";
    const string Demo = "Assets/Scenes/Class21WallJumpDemo.unity";
    const string Training = "Assets/Scenes/Class21WallJumpTraining.unity";
    const string Manual = "Assets/Scenes/Class21WallJumpManual.unity";

    [InitializeOnLoadMethod]
    static void RegisterTrainingSmokeExit()
    {
        if (!Environment.GetCommandLineArgs().Contains("-class21TrainerSmoke")) return;
        // The communicator can stop Play mode when the trainer exits, so this
        // completion hook belongs to the Editor rather than a MonoBehaviour.
        double started = EditorApplication.timeSinceStartup;
        EditorApplication.update += () => {
            if (File.Exists("Diagnostics/training-smoke.done")) EditorApplication.Exit(0);
            else if (EditorApplication.timeSinceStartup - started > 240) EditorApplication.Exit(3);
        };
    }

    [MenuItem("Class21/Create or rebuild scenes")]
    public static void CreateScenes()
    {
        if (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        // The reused example materials use the built-in Standard shaders.
        UnityEngine.Rendering.GraphicsSettings.defaultRenderPipeline = null;
        int currentQuality = QualitySettings.GetQualityLevel();
        for (int i = 0; i < QualitySettings.names.Length; i++)
        {
            QualitySettings.SetQualityLevel(i, false);
            QualitySettings.renderPipeline = null;
        }
        QualitySettings.SetQualityLevel(currentQuality, false);
        EditorSettings.enterPlayModeOptionsEnabled = false;
        CreateScene(24, BehaviorType.Default, Training);
        CreateScene(1, BehaviorType.HeuristicOnly, Manual);
        CreateScene(3, BehaviorType.InferenceOnly, Demo);
        EditorBuildSettings.scenes = new[] {
            new EditorBuildSettingsScene(Demo, true),
            new EditorBuildSettingsScene(Training, true),
            new EditorBuildSettingsScene(Manual, true)
        };
        PlayerSettings.productName = "GAI Class21 - WallJump";
        PlayerSettings.runInBackground = true;
        PlayerSettings.defaultScreenWidth = 1440;
        PlayerSettings.defaultScreenHeight = 900;
        AssetDatabase.SaveAssets();
        ValidateScenes();
        CapturePreview();
        Debug.Log("CLASS21_READY: demo, 24-area training and manual scenes created.");
    }

    static void CreateScene(int count, BehaviorType mode, string path)
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var settingsObject = new GameObject("WallJump Settings");
        var settings = settingsObject.AddComponent<WallJumpSettings>();
        settings.agentRunSpeed = 3;
        settings.agentJumpHeight = 2.75f;
        settings.goalScoredMaterial = AssetDatabase.LoadAssetAtPath<Material>(Example + "Materials/WallJumpCourtSuccess.mat");
        settings.failMaterial = AssetDatabase.LoadAssetAtPath<Material>(Example + "Materials/WallJumpCourtFail.mat");
        settingsObject.AddComponent<ProjectSettingsOverrides>().gravityMultiplier = 2.75f;
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(Example + "Prefabs/WallJumpArea.prefab");
        if (prefab == null) throw new InvalidOperationException("Missing WallJumpArea prefab.");
        for (int i = 0; i < count; i++)
        {
            var area = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            area.name = count == 3 ? new[] { "01 No Wall", "02 Small Wall", "03 Big Wall" }[i] : "WallJump Area " + (i + 1);
            area.transform.position = count == 24 ? new Vector3((i % 6) * 42, 0, (i / 6) * 52) : new Vector3(i * 42, 0, 0);
            var agent = area.GetComponentInChildren<WallJumpAgent>();
            // Keep the spawn collider for sampling, hide its editor-only volume.
            agent.spawnArea.GetComponent<Renderer>().enabled = false;
            agent.forcedConfiguration = count == 24 ? -1 : count == 3 ? i : 2;
            agent.stepPenalty = -0.005f;
            agent.fallPenalty = -0.01f;
            var behavior = agent.GetComponent<BehaviorParameters>();
            behavior.BehaviorType = mode;
            behavior.InferenceDevice = InferenceDevice.Burst;
            if (mode != BehaviorType.InferenceOnly)
            {
                behavior.Model = null;
                agent.noWallBrain = agent.smallWallBrain = agent.bigWallBrain = null;
            }
            var wallScale = agent.wall.transform.localScale;
            wallScale.y = count == 3 ? (i == 0 ? 0 : i == 1 ? 4 : 8) : 8;
            agent.wall.transform.localScale = wallScale;
        }
        var light = new GameObject("Directional Light").AddComponent<Light>();
        light.type = LightType.Directional;
        light.intensity = 1.1f;
        light.transform.rotation = Quaternion.Euler(45, -30, 0);
        RenderSettings.ambientLight = new Color(.65f, .68f, .74f);
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
        var camera = new GameObject("Main Camera").AddComponent<Camera>();
        camera.tag = "MainCamera";
        camera.gameObject.AddComponent<AudioListener>();
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(.045f, .065f, .10f);
        camera.orthographic = true;
        camera.farClipPlane = 800;
        camera.nearClipPlane = .1f;
        camera.cullingMask = ~(1 << LayerMask.NameToLayer("invisible"));
        var center = count == 24 ? new Vector3(105, 0, 78) : count == 3 ? new Vector3(42, 0, 0) : Vector3.zero;
        camera.transform.position = center + new Vector3(0, count == 24 ? 220 : 62, count == 24 ? -150 : -48);
        camera.transform.LookAt(center);
        camera.orthographicSize = count == 24 ? 115 : count == 3 ? 39 : 23;
        var hud = new GameObject("Class21 Controls").AddComponent<Class21Hud>();
        hud.mode = mode == BehaviorType.InferenceOnly ? "PRETRAINED DEMO" : mode == BehaviorType.HeuristicOnly ? "MANUAL PRACTICE" : "PPO TRAINING / 24 AREAS";
        hud.manual = mode == BehaviorType.HeuristicOnly;
        EditorSceneManager.SaveScene(scene, path);
    }

    [MenuItem("Class21/Open pretrained demo")]
    public static void OpenDemo() { Open(Demo); }
    [MenuItem("Class21/Open training scene")]
    public static void OpenTraining() { Open(Training); }
    [MenuItem("Class21/Open manual practice")]
    public static void OpenManual() { Open(Manual); }
    static void Open(string path)
    {
        if (EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) EditorSceneManager.OpenScene(path);
    }

    [MenuItem("Class21/Apply newly trained ONNX models")]
    public static void ApplyTrainedModels()
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        var folder = EditorUtility.OpenFolderPanel("Select run folder containing both ONNX models", "results", "");
        if (string.IsNullOrEmpty(folder)) return;
        foreach (var name in new[] { "SmallWallJump", "BigWallJump" })
            if (!File.Exists(Path.Combine(folder, name + ".onnx")))
                throw new FileNotFoundException("Run folder must contain " + name + ".onnx");
        Directory.CreateDirectory("Assets/Models/Trained");
        foreach (var name in new[] { "SmallWallJump", "BigWallJump" })
            File.Copy(Path.Combine(folder, name + ".onnx"), "Assets/Models/Trained/" + name + ".onnx", true);
        AssetDatabase.Refresh();
        var small = AssetDatabase.LoadAssetAtPath<ModelAsset>("Assets/Models/Trained/SmallWallJump.onnx");
        var big = AssetDatabase.LoadAssetAtPath<ModelAsset>("Assets/Models/Trained/BigWallJump.onnx");
        if (small == null || big == null) throw new InvalidOperationException("ONNX import failed.");
        var scene = EditorSceneManager.OpenScene(Demo);
        foreach (var agent in UnityEngine.Object.FindObjectsByType<WallJumpAgent>())
        {
            agent.noWallBrain = agent.smallWallBrain = small;
            agent.bigWallBrain = big;
            agent.GetComponent<BehaviorParameters>().Model = small;
        }
        UnityEngine.Object.FindAnyObjectByType<Class21Hud>().mode = "NEWLY TRAINED MODELS";
        EditorSceneManager.SaveScene(scene, "Assets/Scenes/Class21WallJumpTrained.unity");
        Debug.Log("Saved separate trained scene; original pretrained demo retained.");
    }

    [MenuItem("Class21/Validate project scenes")]
    public static void ValidateScenes()
    {
        var report = new System.Text.StringBuilder();
        foreach (var path in new[] { Demo, Training, Manual })
        {
            EditorSceneManager.OpenScene(path);
            var agents = UnityEngine.Object.FindObjectsByType<WallJumpAgent>();
            int expected = path == Training ? 24 : path == Demo ? 3 : 1;
            if (agents.Length != expected) throw new Exception(path + ": wrong agent count");
            foreach (var root in SceneManager.GetActiveScene().GetRootGameObjects())
                foreach (var t in root.GetComponentsInChildren<Transform>(true))
                    if (GameObjectUtility.GetMonoBehavioursWithMissingScriptCount(t.gameObject) > 0)
                        throw new Exception("Missing script on " + t.name);
            foreach (var agent in agents)
            {
                if (agent.ground == null || agent.wall == null || agent.goal == null || agent.shortBlock == null)
                    throw new Exception("Missing agent reference");
                var b = agent.GetComponent<BehaviorParameters>();
                var branches = b.BrainParameters.ActionSpec.BranchSizes;
                if (!branches.SequenceEqual(new[] { 3, 3, 3, 2 })) throw new Exception("Incorrect action branches");
                if (agent.GetComponents<RayPerceptionSensorComponent3D>().Length != 2) throw new Exception("Incorrect sensors");
                if (path == Demo && (agent.smallWallBrain == null || agent.bigWallBrain == null)) throw new Exception("Missing demo models");
                if (path == Training && (b.Model != null || agent.smallWallBrain != null || agent.bigWallBrain != null)) throw new Exception("Training model is not cleared");
            }
            report.AppendLine(path + ": PASS, agents=" + agents.Length);
        }
        Directory.CreateDirectory("Diagnostics");
        File.WriteAllText("Diagnostics/scene-validation.txt", report.ToString());
        EditorSceneManager.OpenScene(Demo);
        Debug.Log(report.ToString());
    }

    public static void CreateAndSmoke()
    {
        CreateScenes();
        EditorApplication.isPlaying = true;
    }

    public static void PlayTrainingSmoke()
    {
        EditorSceneManager.OpenScene(Training);
        EditorApplication.isPlaying = true;
    }

    public static void CapturePreview()
    {
        var camera = Camera.main;
        if (camera == null) return;
        var target = new RenderTexture(1440, 900, 24);
        var previous = RenderTexture.active;
        camera.targetTexture = target;
        camera.Render();
        RenderTexture.active = target;
        var image = new Texture2D(1440, 900, TextureFormat.RGB24, false);
        image.ReadPixels(new Rect(0, 0, 1440, 900), 0, 0);
        image.Apply();
        Directory.CreateDirectory("Diagnostics");
        File.WriteAllBytes("Diagnostics/walljump-preview.png", image.EncodeToPNG());
        camera.targetTexture = null;
        RenderTexture.active = previous;
        UnityEngine.Object.DestroyImmediate(image);
        UnityEngine.Object.DestroyImmediate(target);
    }

    [MenuItem("Class21/Build Windows demo")]
    public static void BuildPlayer()
    {
        Directory.CreateDirectory("Builds/WallJump");
        var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions {
            scenes = new[] { Demo }, locationPathName = "Builds/WallJump/WallJump.exe",
            target = BuildTarget.StandaloneWindows64, options = BuildOptions.None
        });
        if (report.summary.result != UnityEditor.Build.Reporting.BuildResult.Succeeded)
            throw new Exception("Build failed: " + report.summary.result);
        Debug.Log("CLASS21_BUILD_OK");
    }
}
