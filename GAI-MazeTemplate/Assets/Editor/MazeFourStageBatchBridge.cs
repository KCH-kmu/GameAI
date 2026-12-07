using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using Newtonsoft.Json.Linq;
[InitializeOnLoad]
public static class MazeFourStageBatchBridge {
    const string Root="Diagnostics/FourStagePPO/batch/";
    static MazeFourStageBatchBridge(){EditorApplication.update+=Tick;}
    static void Tick(){
        if(EditorApplication.isCompiling||EditorApplication.isUpdating||!File.Exists(Root+"request.json"))return;
        try{
            var q=JObject.Parse(File.ReadAllText(Root+"request.json"));string id=(string)q["id"];
            if(File.Exists(Root+"ack.json")&&(string)JObject.Parse(File.ReadAllText(Root+"ack.json"))["id"]==id)return;
            string op=(string)q["op"],result="";
            if(EditorApplication.isPlayingOrWillChangePlaymode&&op!="stop"&&op!="play")return;
            if(op=="prepare")result=MazeFourStageExperiment.Prepare((int)q["round"]);
            else if(op=="play"){EditorApplication.isPlaying=true;result="play requested";}
            else if(op=="play_obstacle_training"){
                var active=UnityEngine.SceneManagement.SceneManager.GetActiveScene();
                if(active.path!=MazeObstacleTrainingSetup.Target){if(active.isDirty)throw new Exception("Unsaved scene "+active.path);EditorSceneManager.OpenScene(MazeObstacleTrainingSetup.Target);}
                EditorApplication.isPlaying=true;result="play requested in "+MazeObstacleTrainingSetup.Target;
            }
            else if(op=="evaluate_plan"){
                AssetDatabase.Refresh();result=MazeTeacherCollection.Start((string)q["plan"]);
            }
            else if(op=="stop"){
                if(EditorApplication.isPlayingOrWillChangePlaymode){EditorApplication.isPlaying=false;return;}
                result="stopped";
            }
            else if(op=="evaluate"){
                AssetDatabase.Refresh();result=MazeTeacherCollection.Start("fourstage-eval-"+(int)q["round"]+".json");
            }
            else if(op=="restore"){
                result=MazeIntegratedTrainingSetup.Restore();EditorSceneManager.OpenScene("Assets/AIG-Works/MazeProject/Scenes/MazeHumanRecoveryRecording.unity");
            }else throw new Exception("Unknown batch command");
            File.WriteAllText(Root+"ack.json",new JObject{{"id",id},{"ok",true},{"result",result}}.ToString());
        }catch(Exception ex){
            var q=JObject.Parse(File.ReadAllText(Root+"request.json"));File.WriteAllText(Root+"ack.json",new JObject{{"id",q["id"]},{"ok",false},{"error",ex.ToString()}}.ToString());
        }
    }
}
